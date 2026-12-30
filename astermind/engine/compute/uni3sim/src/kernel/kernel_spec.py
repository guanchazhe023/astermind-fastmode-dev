"""Production contracts for single-kernel prediction.

These objects deliberately exclude profiler truth such as runtime kernel names,
measured duration, and counters. Those belong to ``evaluation.kernel``.
"""

from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import repeat
import math
from operator import is_
from types import MappingProxyType
from typing import Any, Mapping, Optional, Tuple

from . import prediction_cache as _prediction_cache
from .hardware_ids import SM90_SOURCE_HARDWARE_IDS
from .launch_config import (
    CannGemmLaunchProgram,
    CannGemmTilePipelineProgram,
    FiaCrossDomainLaunchProgram,
    GpuCtaRasterProgram,
    LaunchConfig,
)
from .launch_config.block_fp8_gemm import (
    BLOCK_FP8_GEMM_ALGORITHMS, MXFP8_MARLIN_ALGORITHM, MXFP8_MARLIN_SOURCE_ALGORITHM,
    VLLM027_EXPERT_QUANT, VLLM027_GROUP_CUDA, VLLM027_GROUP_TRITON,
)
from .launch_config.flash_attn_workload import DENSE_FLASHMLA_PREFIXES, FA3_PREFILL_COMBINE_ALGORITHM
from .launch_config.gemm_workload import CUBLASLT129_OBSERVED_HARDWARE, TORCH213_FP16_OBSERVED_HARDWARE
from .launch_config.launch_program import gemm_raster_shape
from .model_contract import (
    K3_NOPE_GATE_VARIANTS, K3_NOPE_KEY_VARIANTS, K3_NOPE_QUERY_VARIANTS, K3_NOPE_VARIANTS,
    MACA_INDUCTOR_LLAMA_ROTARY,

    BF16_NVJET_SMALL_M_SPLIT_K_SOURCES,
    SM80_BF16_REFERENCES, SM80_SPLIT_REFERENCES, SM80_ORDERED_GEMM, SM80_PARALLEL_GEMM,
    PACKED_SPLIT_K_REDUCERS, STRIDED_PLANE_REDUCERS, SM90_LINEAR_CLUSTER_GEMM, DENSE_OGS_GEMM,
    MACA_PARTITIONED_GEMM,
    SM90_DEEPGEMM_BF16,
    CANN_ROTARY_MUL_ALGORITHM, CANN_ROTARY_MUL_HEAD_ATTRIBUTE,
    MACA_VLLM024_PAGED_KV_ALGORITHM,
    PredictionDiagnostics,
    SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER,
    SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER,
    SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER,
    SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER,
    SOURCE_BOUND_SILU_NONRECURRENT_CTA_PIPELINE_PARAMETER,
    SOURCE_BOUND_WARP_SLOT2_INSTRUCTIONS_PARAMETER,
    SOURCE_BOUND_TENSOR_ITERATOR_COPY_TASK_PARAMETER,
    SOURCE_BF16_CONVERSION_OPERATIONS_PARAMETER,
    SOURCE_CANN_BF16_ELEMENTWISE_DAG_PARAMETER,
    SOURCE_CANN_ROPE_GATHER_V3_PROGRAM_PARAMETER,
    SOURCE_CANN_ROPE_INDEX_SELECT_COUNT_PARAMETER,
    SOURCE_VLLM_ASCEND_SPLIT_QKV_RMSNORM_ROPE_PROGRAM_PARAMETER,
    MACA_BF16_W1_ROUTER_PROGRAM,
    SOURCE_FUSED_MOE_W2_ROUTED_WEIGHT_PROGRAM_PARAMETER,
    SOURCE_METAX_ROPE_VLLM_0_8_5_ABI10_PROGRAM_PARAMETER,
    SOURCE_METAX_ROPE_VLLM_0_9_1_ABI11_PROGRAM_PARAMETER,
    SOURCE_METAX_ROPE_VLLM_0_24_0_ABI13_PROGRAM_PARAMETER,
    SOURCE_VLLM_0_24_0_ACT_AND_MUL_PROGRAM_PARAMETER,
    SOURCE_QK_ROPE_LOOP_PARAMETER,
    SOURCE_RMSNORM_VLLM_0_8_5_MACA_3_7_2_PROGRAM_PARAMETER,
    SOURCE_PYTORCH_BF16_BINARY_TENSOR_ITERATOR_TASK_PARAMETER,
    SOURCE_PYTORCH_CPP_EXTENSION_INDEPENDENT_CTA_MEMORY_TASK_PARAMETER,
    SOURCE_METAX_BF16_GROUPED_STRIDED_COPY_PARAMETER,
    SOURCE_SCALAR_KV_LOOP_PARAMETER,
    SOURCE_VECTORIZED_KV_COPY_PARAMETER,
    SOURCE_VECTOR_ELEMENTS_PER_THREAD_PARAMETER,
)


UNQUANTIZED_16BIT_GEMM_DTYPES = {
    "unquantized_fp16_flops_bytes_v1": "fp16",
    "unquantized_bf16_flops_bytes_v1": "bf16",
}

BF16_EXPERT_MATH_CONTRACTS = {
    "unquantized_bf16_swiglu_v1": "unbound_bf16_expert_source_math",
    "unquantized_bf16_grouped_swiglu_v1": "unbound_grouped_bf16_expert_source_math",
    "unquantized_bf16_legacy_grouped_swiglu_v1": "unbound_bf16_expert_source_math",
}


def glm_sm90_decode_threshold(heads: int) -> int:
    """vLLM 0.30 FlashMLASparseMetadataBuilder, SM90 without HiSparse."""
    return 128 if heads in (16, 32) else 256


def glm_packed_local_heads(shape, variant, attrs):
    """vLLM 0.30 chooses the sparse batch path before DCP gathers queries."""
    gathered = shape["num_query_heads"]
    if "packed_local_query_heads" not in attrs:
        return gathered
    local = attrs["packed_local_query_heads"]
    # FlashMLASparseMetadataBuilder sizes the scheduler on the local
    # heads. Both mixed and separate decode must still fit that tile.
    program = attrs["packed_sparse_program"]
    if (type(local) is not int or not 0 < local < gathered <= 64
            or gathered % local or variant != "dsa_sparse_decode"
            or program not in ("sm90_fp8_flattened", "sm90_fp8_native_decode")
            or not glm_packed_remap_supported(program, local)):
        raise ValueError("packed DCP requires whole gathered lanes within the local 64-head tile")
    return local


def glm_packed_remap_supported(program: str, heads: int) -> bool:
    """Mixed FP8 below MIN_HEADS_FOR_BF16_PREFILL, separate decode/prefill above."""
    if program == "sm90_fp8_flattened":
        return 0 < heads < 32
    return program in ("sm90_fp8_native_decode", "sm90_fp8_bf16_prefill") and heads in (32, 64)


class _CachedVectorParameterSchemas(list):
    """Avoid recompiling an already validated closed vector schema family."""

    def __init__(self, schemas):
        super().__init__()
        self._schemas = schemas

    def __contains__(self, value):
        return frozenset(value) in self._schemas

    def __iter__(self):
        return iter(())

    def append(self, value):
        del value

    def extend(self, values):
        del values


class _PrunedVectorParameterSchemas:
    """Build only closed schemas that can still equal the input parameters.

    Vector launch validation expresses a closed schema as additive branches.
    A branch that has already introduced a parameter absent from the launch
    being validated cannot become a match later: no branch removes a
    parameter.  Retaining only subsets of the submitted parameter names is
    therefore equivalent to building the full family for membership while
    avoiding its combinatorial intermediate states.
    """

    def __init__(self, parameter_names):
        self._parameter_names = frozenset(parameter_names)
        self._schemas = {frozenset()}

    def __contains__(self, value):
        return frozenset(value) in self._schemas

    def __iter__(self):
        return iter(self._schemas)

    def append(self, value):
        schema = frozenset(value)
        if schema <= self._parameter_names:
            self._schemas.add(schema)

    def extend(self, values):
        for value in values:
            self.append(value)


_VECTOR_PARAMETER_SCHEMA_CACHE = {}


def flashinfer_fp8_partition_limitation(experts: int, ep: int) -> str | None:
    """FlashInfer CUTLASS runMoe requires equal contiguous expert intervals.

    cutlass_fused_moe_kernels.cuh checks divisibility and computes each
    interval start as the local expert count times ep_rank. This restriction
    belongs to that provider, independently of logical expert placement.
    """
    if experts % ep:
        return (f"FlashInfer CUTLASS FP8 requires equal expert partitions, "
                f"{experts} experts cannot be divided evenly over EP{ep}")
    return None


def fp8_moe_block_size(hidden: int, intermediate: int) -> int | None:
    """vLLM 0.30 fused_moe/oracle/fp8.py, refine_fp8_moe_block_shape.

    For a square block128 checkpoint, split each scale on both matrix
    axes. Only Triton accepts a refined grid. This is local geometry,
    independent of backend selection and source version checks.
    """
    if any(type(n) is not int or n <= 0 for n in (hidden, intermediate)):
        raise ValueError("FP8 expert dimensions must be positive integers")
    block = math.gcd(128, intermediate, hidden)
    return block if block >= 32 else None


def _expert_integers(values, field):
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{field} must contain integers")
    result = tuple(values)
    for value in result:
        if type(value) is not int and (isinstance(value, bool) or not isinstance(value, int)):
            raise TypeError(f"{field} must contain integers")
    return result


def _expert_counts(values, field, experts):
    # Exact integers have ordinary ordering. Keep the elementwise checks
    # for subclasses and validate every type before reporting a bad count.
    if type(values) is tuple and all(map(is_, map(type, values), repeat(int))):
        if len(values) == experts and min(values, default=0) >= 0:
            return values
    else:
        counts = _expert_integers(values, field)
        if len(counts) == experts and not any(value < 0 for value in counts):
            return counts
    raise ValueError(f"{field} must contain one non-negative count per expert")


def linear_expert_partition(num_experts: int, world_size: int, rank: int) -> tuple[int, ...]:
    """Contiguous base/remainder placement, including empty expert ranks.

    vLLM0.30 expert_map_manager.determine_expert_map with EPLB disabled
    gives the first remainder ranks one extra expert.
    """
    if (type(num_experts) is not int or num_experts < 1 or type(world_size) is not int or world_size < 1
            or type(rank) is not int or not 0 <= rank < world_size):
        raise ValueError("linear expert placement requires positive experts/world and an in-range rank")
    base, remainder = divmod(num_experts, world_size)
    start = rank * base + min(rank, remainder)
    return tuple(range(start, start + base + (rank < remainder)))


def bf16_bmm_reference_span(strides, shape):
    """Byte span of a BLAS-compatible disjoint matrix view, or None."""
    if min(strides) <= 0 or min(strides[1:]) != 2:
        return None
    span = 2
    for stride, size in sorted(zip(strides, shape, strict=True)):
        if size > 1 and stride < span:
            return None
        span += (size - 1) * stride
    return span


def validate_bf16_bmm_views(raw, b, m, n, k):
    """Validate disjoint BF16 matrices against the extent of each backing allocation."""
    if not isinstance(raw, (tuple, list)) or len(raw) != 3:
        raise ValueError("BMM source requires A, B and C views")
    for view, extent in zip(raw, ((b, m, k), (b, k, n), (b, m, n)), strict=True):
        if (not isinstance(view, (list,tuple)) or len(view) != 5 or
                any(type(x) is not int or x < 0 or x % 2 for x in view)):
            raise ValueError("BMM source views require BF16 byte strides, offset and capacity")
        span = bf16_bmm_reference_span(view[:3], extent)
        if span is None:
            raise ValueError("BMM source views require nonoverlapping matrices with a unit-stride axis")
        if span + view[3] > view[4]:
            raise ValueError("BMM source view exceeds its backing")
    return tuple(tuple(v) for v in raw)


UNIDENTIFIED_GEMM_OBSERVATION = "observed_gemm_grid_only"


class KernelType(str, Enum):
    GEMM = "GEMM"
    FLASH_ATTN = "FLASH_ATTN"
    EAGER_ATTN = "EAGER_ATTN"
    SPARSE_ATTN_INDEXER = "SPARSE_ATTN_INDEXER"
    SPARSE_ATTN = "SPARSE_ATTN"
    KV_CACHE = "KV_CACHE"
    FUSED_MOE = "FUSED_MOE"
    UNFUSED_MOE = "UNFUSED_MOE"
    VECTOR = "VECTOR"
    COMMUNICATION = "COMMUNICATION"
    MEMCPY = "MEMCPY"
    KV_OFFLOAD = "KV_OFFLOAD"

    @classmethod
    def parse(cls, value: "KernelType | str") -> "KernelType":
        if isinstance(value, cls):
            return value
        if not isinstance(value, str) or not value.strip():
            raise TypeError("kernel kind must be a non-empty string or KernelType")
        normalized = value.strip().upper().replace("-", "_")
        aliases = {
            "FLASHATTN": cls.FLASH_ATTN,
            "EAGERATTN": cls.EAGER_ATTN,
            "SPARSEATTNINDEXER": cls.SPARSE_ATTN_INDEXER,
            "SPARSEATTN": cls.SPARSE_ATTN,
            "KVCACHEUPDATE": cls.KV_CACHE,
            "KV_CACHE_UPDATE": cls.KV_CACHE,
            "FUSEDMOE": cls.FUSED_MOE,
            "UNFUSEDMOE": cls.UNFUSED_MOE,
            "NORM": cls.VECTOR,
            "COLLECTIVE": cls.COMMUNICATION,
            "CUSTOM_COMM": cls.COMMUNICATION,
            "ROTARY": cls.VECTOR,
            "ACTIVATION": cls.VECTOR,
            "REDUCE": cls.VECTOR,
            "GATHER": cls.VECTOR,
            "ELEMENTWISE": cls.VECTOR,
            "MOE_SORT": cls.VECTOR,
            "MOE_HISTOGRAM": cls.VECTOR,
        }
        if normalized in aliases:
            return aliases[normalized]
        try:
            return cls(normalized)
        except ValueError as exc:
            raise ValueError(f"unknown kernel kind: {value!r}") from exc


def has_dense_matrix_raster(kernel):
    """The source binds the contraction storage as well as CTA traversal."""
    if kernel.kind is not KernelType.GEMM or kernel.launch is None:
        return False
    raster = kernel.launch.source_program
    return (isinstance(raster, GpuCtaRasterProgram) and raster.dense_operand_dtype == kernel.dtype
        and kernel.variant in ("gemm", "batched_gemm") and kernel.attributes["beta"] == 0
        and kernel.attributes["output_dtype"] in (None, kernel.dtype)
        and (kernel.variant != "batched_gemm" or kernel.attributes["weight_dtype"] == kernel.dtype)
        and kernel.launch.tiling is not None and raster.k_slices == kernel.launch.tiling.split_k)


def canonical_physical_algorithm(
        hardware_id: str, kind: KernelType, variant: str,
        algorithm: str) -> str:
    """Return the source-neutral physical implementation identity.

    Dataset observations and Serving launch selection can have different
    provenance labels for the same physical launch.  Forward must not branch
    on that provenance, so every KernelSpec crosses this normalization boundary
    before reaching a predictor.
    """

    if hardware_id in ("nvidia_a800", "nvidia_h200", "nvidia_h20") and kind is KernelType.GEMM:
        if variant in ("gemm", "batched_gemm", "moe_router") and (
                algorithm == "observed_gemm:gemm"
                or algorithm.startswith("cublaslt_injected_gemm")):
            return "nvidia_cublaslt_gemm"
        if variant == "gemv" and algorithm in {
                "observed_gemm:gemv", "cublaslt_injected_gemv"}:
            return "nvidia_cublas_gemv"
    if hardware_id == "metax_c500" and kind is KernelType.GEMM:
        if variant in ("gemm", "batched_gemm", "moe_router") and algorithm in {
                "mcblas_bf16_gemm", "mcblas_injected_gemm:gemm",
                "observed_mcblas_gemm:gemm"}:
            return "metax_mcblas_gemm"
        if variant == "gemv" and algorithm in {
                "observed_gemm:gemv", "mcblas_gemv", "mcblas_gemv_wave"}:
            return "metax_mcblas_gemv"
    if hardware_id == "ascend_910b" and kind is KernelType.GEMM:
        if algorithm in {
                "cann_matmul", "cann_injected_matmul",
                "observed_gemm:gemm"}:
            return "ascend_cann_matmul"
        if algorithm == "observed_gemm:gemv":
            return "ascend_cann_gemv"

    aliases = {
        "metax_flash_attn_lut": "metax_flash_attention_generic",
    }
    if algorithm in aliases:
        return aliases[algorithm]
    if algorithm.startswith("observed_metax_"):
        return algorithm[len("observed_"):]
    if (hardware_id == "metax_c500"
            and kind is KernelType.FLASH_ATTN
            and algorithm.startswith("observed_flash_attention:")):
        return "metax_flash_attention_generic"
    if algorithm.startswith("observed_flash_attention:"):
        return f"flash_attention:{algorithm.split(':', 1)[1]}"
    return algorithm


MOE_FILL_ROLES = (
    "sorted_token_ids",
    "expert_ids",
    "num_tokens_post_padded",
)

MOE_CAST_ROLES = (
    "finalize_weights",
    "topk_ids",
    "expert_tokens",
)

PAGED_KV_CACHE_ATTRIBUTES = MappingProxyType({
    "cache_layout": "paged",
    "cache_head_layout": "nhd",
    "kv_cache_dtype": "auto",
    "cache_storage_matches_input": True,
    "slot_mapping_all_valid": True,
    "vector_copy_base_alignment_bytes": 16,
})


VLLM_MNNVL_LAMPORT = "vllm_mnnvl_lamport"
NCCL_NVLINK_RING = "nccl_nvlink_ring"
DECLARED_TP_RING_DTYPES = MappingProxyType({
    "declared_ring_" + dtype: dtype for dtype in ("bf16", "fp32", "int32", "uint8")
})
VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM = "vllm_mnnvl_fused_allreduce_rmsnorm"
VLLM_TORCH_SYMM_MEM_ALLREDUCE = "vllm_torch_symm_mem_allreduce"
# Source scope is one complete, contiguous GLM BF16 activation row.
VLLM_GLM_ALLREDUCE_BF16_ROW_BYTES = 6144 * 2
_VLLM_SM90_FUSED_ALLREDUCE_MAX_BYTES = {4: 2 * 1024**2, 8: 512 * 1024}
_VLLM_SM90_SYMM_MEM_ALLREDUCE_BYTES = {
    # vLLM's FlashInfer and IPC custom branches take priority over Torch.
    # TP4 custom AR has a strict 8 MiB ceiling. TP8 FlashInfer includes 512 KiB.
    4: (8 * 1024**2, 32 * 1024**2),
    8: (512 * 1024 + 1, 64 * 1024**2),
}


def vllm_mnnvl_fused_allreduce_rmsnorm_payload_supported(
        participant_count: int, payload_bytes: int) -> bool:
    """vLLM 0.30 SM90 model-level norm fusion admission at width 6144.

    vLLM selects these per-rank budgets in allreduce_rms_fusion.py. The
    FlashInfer 0.6.18.post1 AUTO workspace is sized for both the maximum
    admitted one-shot shape and the rounded maximum two-shot shape.
    """
    return (type(participant_count) is int and participant_count in _VLLM_SM90_FUSED_ALLREDUCE_MAX_BYTES
        and type(payload_bytes) is int
        and 0 < payload_bytes <= _VLLM_SM90_FUSED_ALLREDUCE_MAX_BYTES[participant_count]
        and payload_bytes % VLLM_GLM_ALLREDUCE_BF16_ROW_BYTES == 0)


def vllm_torch_symm_mem_allreduce_payload_supported(
        participant_count: int, payload_bytes: int) -> bool:
    """Qualified vLLM 0.30 SM90 plain multicast branch after source priority."""
    if (type(participant_count) is not int or participant_count not in _VLLM_SM90_SYMM_MEM_ALLREDUCE_BYTES
            or type(payload_bytes) is not int or payload_bytes % VLLM_GLM_ALLREDUCE_BF16_ROW_BYTES):
        return False
    first, last = _VLLM_SM90_SYMM_MEM_ALLREDUCE_BYTES[participant_count]
    return first <= payload_bytes <= last


def vllm_mnnvl_lamport_payload_supported(operation: str, payload_bytes: int, participants: int) -> bool:
    """vLLM 0.30 BF16 dimension-zero source for qualified TP2/TP4 multicast."""
    if type(participants) is not int or participants not in (2, 4) or type(payload_bytes) is not int or payload_bytes <= 0:
        return False
    if operation == "all_gather":
        maximum_mib = 8 if participants == 2 else 4
        return payload_bytes % 16 == 0 and payload_bytes <= maximum_mib * 1024**2
    if operation == "reduce_scatterv":
        return payload_bytes % (16 * participants) == 0 and payload_bytes <= 16 * 1024**2
    return False


def communication_backend(model: str) -> str:
    if model not in ("communication_roofline", "protobridge_surrogate"):
        raise ValueError("communication must be communication_roofline or protobridge_surrogate")
    return model


@dataclass(frozen=True)
class ScaleUpNetwork:
    """Installed full-duplex peer fabric, rated per GPU and direction."""

    link: str
    bandwidth_bytes_s: float
    latency_ns: float | None
    max_devices: int | None = None

    @classmethod
    def parse(cls, obj):
        fields = {"link", "bandwidth_bytes_s", "latency_ns"}
        if not isinstance(obj, dict) or set(obj) not in (fields, fields | {"max_devices"}):
            raise ValueError("deployment.scale_up requires link, bandwidth_bytes_s and latency_ns, optional max_devices")
        if "max_devices" in obj and obj["max_devices"] is None:
            raise ValueError("scale_up.max_devices must be an integer")
        return cls(**obj)

    def manifest(self):
        result = dict(link=self.link, bandwidth_bytes_s=self.bandwidth_bytes_s, latency_ns=self.latency_ns)
        if self.max_devices is not None:
            result["max_devices"] = self.max_devices
        return result

    def __post_init__(self):
        from .hardware_spec import SCALE_UP_LINKS
        if self.max_devices is not None and (type(self.max_devices) is not int or self.max_devices < 2):
            raise ValueError("scale_up.max_devices must be an integer of at least two")
        if self.link not in (*SCALE_UP_LINKS, "nvlink", "metaxlink", "hccs"):
            raise ValueError("scale_up.link must identify a device peer interface")
        rate, delay = self.bandwidth_bytes_s, self.latency_ns
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("scale_up.bandwidth_bytes_s must be positive per GPU per direction")
        if delay is not None and (type(delay) not in (int, float) or not math.isfinite(delay) or delay < 0):
            raise ValueError("scale_up.latency_ns requires a nonnegative delay or null")

    def validate_device(self, hardware):
        hardware.resolve_scale_up(self)

    def require_group(self, hardware_id, size):
        if self.max_devices is not None and size > self.max_devices:
            raise NotImplementedError(
                f"{hardware_id}: {size} devices exceed the {self.link} domain of {self.max_devices}. "
                "Provide the inter-domain network and rank-to-port mapping, including shared ports "
                "and the one-way rate in B/s per port, or compare a smaller local group separately.")


@dataclass(frozen=True)
class PhysicalTransferConfig:
    """Complete physical inputs for communication and data movement."""

    algorithm: str
    bytes: int
    direction: str
    link: str
    topology: Optional[str] = None
    tier: Optional[str] = None
    participants: Tuple[int, ...] = ()
    operation: Optional[str] = None
    bytes_semantics: Optional[str] = None
    source_rank: Optional[int] = None
    destination_rank: Optional[int] = None
    ring_order: Tuple[int, ...] = ()
    reduction: Optional[str] = None
    backend: Optional[str] = None
    resource_id: Optional[str] = None
    backend_config_sha256: Optional[str] = None
    # Framework collective implementation when the caller binds a distinct
    # communication service.
    implementation: Optional[str] = None
    # In participants order. Equal IDs identify a shared physical NIC, not
    # an assumed device-local link. Bilateral IB uses one node port identity
    # at each end, sharing node TX/RX independently across routes/GPUs.
    participant_nic_ids: Tuple[str, ...] = ()
    # Bilateral GPUDirect bandwidth scenario. The receiver limit is derived
    # from its HWSpec (HBM, PCIe and network), never from workload timings.
    destination_hardware_id: Optional[str] = None
    destination_bandwidth_bytes_s: Optional[float] = None
    # Ordered variable collective segments: all_gatherv input per rank or
    # reduce_scatterv output per rank. bytes is their sum, never a mean rank.
    partition_bytes: Tuple[int, ...] = ()
    # Explicit directed payloads of one switch collective, in participants
    # order. Unlike a per-rank uniform all-to-all extent, bytes is the sum
    # of all nonlocal matrix entries. Empty preserves the existing program.
    traffic_matrix_bytes: Tuple[Tuple[int, ...], ...] = ()
    # The source-captured GLM TP8 row-pair all-reduce can be a CUDA graph node.
    cuda_graph_replayed: bool = False
    # Deployment-selected full-duplex network. Absent for on-chip/legacy links.
    port_bandwidth_bytes_s: float | None = None
    port_latency_ns: float | None = None
    # Explicit communication selection is independent of the compute method.
    # None preserves the method-dependent price of legacy calls.
    communication: Optional[str] = None
    # Ports in path order per directed endpoint. Rates are in bytes/s.
    io_resources: Tuple[Tuple[str, float], ...] = ()
    # Physical placement in participant order. Hierarchical groups are uniform.
    collective_node_ids: Tuple[str, ...] = ()
    scale_up: ScaleUpNetwork | None = None

    def _validate_c2c_path(self):
        # Resource names identify calendar lanes. Empty names, extra
        # segments or rank aliases would merge or split physical ports.
        if (self.communication != "communication_roofline" or self.direction not in ("load", "evict")
                or len(self.io_resources) != 3):
            raise ValueError("C2C requires explicit host ports and communication_roofline")
        gpu, port, memory = (key.split(":") for key, _ in self.io_resources)
        lane = "rx" if self.direction == "load" else "tx"
        if (len(gpu) != 4 or gpu[1] != "gpu" or gpu[3] != lane
                or not gpu[2].isascii() or not gpu[2].isdecimal() or len(gpu[2]) > 1 and gpu[2][0] == "0"
                or len(port) != 4 or port[1] != "c2c" or port[3] not in (lane, "shared")
                or len(memory) != 3 or memory[1] != "memory"
                or any(not name or name != name.strip() for name in (port[2], memory[2]))):
            raise ValueError("C2C requires a physical rank, CPU port and host memory matching the direction")

    def validate_scale_up(self, hardware):
        """A hierarchical collective consumes separate local domains on each node."""
        if self.collective_node_ids:
            from collections import Counter
            size = max(Counter(self.collective_node_ids).values())
        elif self.link in ("infiniband", "roce", "pcie", "fpga-intra-card"):
            return
        else:
            size = len(self.participants)
        hardware.require_scale_up_group(size, scale_up=self.scale_up)

    def __post_init__(self) -> None:
        if self.scale_up is not None:
            if (not isinstance(self.scale_up, ScaleUpNetwork) or not self.backend
                    or not self.collective_node_ids and self.link != self.scale_up.link):
                raise ValueError("scale_up must match the local communication link")
            if self.implementation not in (None, NCCL_NVLINK_RING, *DECLARED_TP_RING_DTYPES):
                raise NotImplementedError(f"{self.implementation} needs its native fabric service")
        if type(self.collective_node_ids) is not tuple:
            raise TypeError("collective node IDs must be a tuple")
        if self.collective_node_ids:
            nodes = self.collective_node_ids
            if (len(nodes) != len(self.participants) or any(type(n) is not str or not n for n in nodes)
                    or self.operation not in ("all_reduce", "all_gather", "all_gatherv", "reduce_scatterv", "all_to_all")
                    or not (self.link == "infiniband" or self.link == "roce" and self.port_bandwidth_bytes_s is not None)):
                raise ValueError("multi-host collectives require node IDs and InfiniBand or explicit RoCE ports")
            groups = tuple(dict.fromkeys(nodes))
            if len(groups) < 2 or (self.operation in ("all_reduce", "all_gather")
                    and nodes != tuple(n for n in groups for _ in range(len(nodes) // len(groups)))):
                raise NotImplementedError("hierarchical collectives require uniform contiguous node groups")
        if type(self.io_resources) is not tuple:
            raise TypeError("io_resources must be a tuple")
        if self.io_resources:
            if self.communication is None or not (
                    self.scale_up is not None or self.link in ("pcie", "nvlink_c2c") and self.backend is None or
                    self.link == "infiniband" and (self.operation == "send_recv" or self.collective_node_ids)
                    or self.link == "roce" and self.port_bandwidth_bytes_s is not None):
                raise ValueError("I/O resources require explicit host PCIe/C2C, InfiniBand or a scale-out port")
            seen = {}
            for entry in self.io_resources:
                if type(entry) is not tuple or len(entry) != 2:
                    raise ValueError("expected an I/O port and bandwidth")
                key, rate = entry
                if (type(key) is not str or not key.startswith("io:")
                        or type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0):
                    raise ValueError("I/O resources require unique ports and finite positive capacities")
                shared = (self.collective_node_ids and key.startswith(("io:nic:", "io:network:", "io:switch:", "io:node:"))
                          or self.scale_up is not None and key.startswith("io:local:"))
                if key in seen and (not shared or seen[key] != rate):
                    raise ValueError("I/O resources require unique ports or a shared port with one capacity")
                seen[key] = rate
        if self.communication is not None:
            expected = communication_backend(self.communication)
            if self.backend is not None and self.backend != expected:
                raise ValueError("physical transfer backend conflicts with communication")
            if self.backend is None and self.link not in ("pcie", "nvlink_c2c"):
                raise ValueError("communication requires a collective or host DMA transfer")
            if self.link == "nvlink_c2c":
                self._validate_c2c_path()
        if (self.destination_hardware_id is None) != (
                self.destination_bandwidth_bytes_s is None):
            raise ValueError("bilateral transfer requires receiver identity and bandwidth")
        if self.destination_hardware_id is not None:
            from astermind.engine.compute.uni3sim.src.kernel.hardware_ids import canonical_hardware_id
            canonical_hardware_id(self.destination_hardware_id)
            value = self.destination_bandwidth_bytes_s
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError("receiver bandwidth must be finite and positive")
            if (self.operation != "send_recv" or self.link != "infiniband"
                    or self.backend != "communication_roofline"):
                raise ValueError("bilateral transfer requires analytical InfiniBand send_recv")
        if self.implementation == VLLM_MNNVL_LAMPORT:
            participants = len(self.participants)
            if (self.link != "nvlink" or self.backend != "communication_roofline"
                    or self.bytes_semantics != "per_rank_input"
                    or not vllm_mnnvl_lamport_payload_supported(self.operation, self.bytes, participants)
                    or (self.operation == "reduce_scatterv"
                        and self.partition_bytes != (self.bytes // participants,) * participants)):
                raise ValueError("vLLM MNNVL Lamport requires an aligned TP2/TP4 NVLink gather or uniform scatter")
        elif self.implementation in (VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM, VLLM_TORCH_SYMM_MEM_ALLREDUCE):
            payload_supported = (vllm_mnnvl_fused_allreduce_rmsnorm_payload_supported
                if self.implementation == VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM
                else vllm_torch_symm_mem_allreduce_payload_supported)
            if (self.operation != "all_reduce" or self.link != "nvlink"
                    or self.backend != "communication_roofline" or self.algorithm != "mesh"
                    or self.topology != "fully_connected" or self.bytes_semantics != "per_rank_input"
                    or not payload_supported(len(self.participants), self.bytes)):
                raise ValueError("vLLM multicast all-reduce requires admitted complete BF16 rows and a TP4/8 NVLink mesh")
        elif self.implementation not in (
                None, NCCL_NVLINK_RING, *DECLARED_TP_RING_DTYPES, "sglang_custom_all_reduce_v2",
                "sglang_flashinfer_allreduce_residual_rmsnorm", "vllm_pynccl_ep_hidden_graph"):
            raise ValueError(
                f"unknown transfer implementation: {self.implementation!r}")
        if self.implementation == NCCL_NVLINK_RING:
            if (self.algorithm != "ring" or self.link != "nvlink" or self.backend not in ("communication_roofline", "protobridge_surrogate")
                    or self.operation not in ("all_reduce", "all_gather") or self.bytes_semantics != "per_rank_input"):
                raise ValueError("NCCL NVLink ring requires per-rank all-reduce or all-gather input")
        elif self.implementation in DECLARED_TP_RING_DTYPES:
            dtype = DECLARED_TP_RING_DTYPES[self.implementation]
            width = DTYPE_BYTES[dtype]
            if dtype in ("uint8", "int32") and self.operation != "all_gather":
                raise ValueError("integer TP ring only supports all_gather")
            if (self.algorithm != "ring" or self.link != "nvlink" or self.backend != "communication_roofline"
                    or self.operation not in ("all_reduce", "all_gather") or self.bytes % width
                    or self.bytes_semantics != "per_rank_input"):
                raise ValueError("declared TP ring needs complete typed inputs, NVLink and its analytical backend")
        elif self.implementation == "vllm_pynccl_ep_hidden_graph":
            if (self.operation not in ("all_gatherv", "reduce_scatterv")
                    or self.link != "nvlink" or self.backend not in ("communication_roofline", "protobridge_surrogate")
                    or self.algorithm != "pairwise" or self.topology != "fully_connected"):
                raise ValueError("vLLM EP graph service requires an NVLink variable collective")
        elif self.implementation not in (None, VLLM_MNNVL_LAMPORT) and (
                self.operation != "all_reduce" or self.link != "nvlink"):
            raise ValueError(
                "the SGLang custom all-reduce implementation applies only to "
                "NVLink all_reduce")
        for name in ("algorithm", "direction", "link"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"transfer {name} must be non-empty")
            object.__setattr__(self, name, value.strip().lower())
        for name in (
                "topology", "tier", "operation", "bytes_semantics",
                "reduction", "backend"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"transfer {name} cannot be empty")
                object.__setattr__(self, name, value.strip().lower())
        if self.resource_id is not None:
            if (not isinstance(self.resource_id, str)
                    or not self.resource_id.strip()):
                raise ValueError("transfer resource_id cannot be empty")
            object.__setattr__(
                self, "resource_id", self.resource_id.strip())
        if self.backend_config_sha256 is not None:
            if (not isinstance(self.backend_config_sha256, str)
                    or not self.backend_config_sha256.strip()):
                raise ValueError(
                    "transfer backend_config_sha256 cannot be empty")
            object.__setattr__(
                self,
                "backend_config_sha256",
                self.backend_config_sha256.strip(),
            )
        if isinstance(self.bytes, bool) or not isinstance(self.bytes, int):
            raise TypeError("transfer bytes must be an integer")
        if self.bytes < 0:
            raise ValueError("transfer bytes cannot be negative")
        object.__setattr__(self, "bytes", self.bytes)
        if not isinstance(self.participants, (list, tuple)):
            raise TypeError("transfer participants must be a list or tuple")
        participants = tuple(self.participants)
        if any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in participants):
            raise TypeError("transfer participant ranks must be integers")
        if any(rank < 0 for rank in participants):
            raise ValueError("transfer participant ranks cannot be negative")
        if len(participants) != len(set(participants)):
            raise ValueError("transfer participant ranks must be unique")
        object.__setattr__(self, "participants", participants)
        if type(self.cuda_graph_replayed) is not bool:
            raise TypeError("cuda_graph_replayed must be a boolean")
        if self.cuda_graph_replayed:
            routed_embedding = self.implementation is None and self.backend == "protobridge_surrogate" and self.algorithm == "ring"
            fused_norm = self.implementation == VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM
            if not (self.operation == "all_reduce" and self.link == "nvlink" and len(participants) == 8
                    and self.direction == "collective" and self.reduction == "sum"
                    and self.bytes_semantics == "per_rank_input"
                    and self.bytes in (VLLM_GLM_ALLREDUCE_BF16_ROW_BYTES, 2 * VLLM_GLM_ALLREDUCE_BF16_ROW_BYTES)
                    and (routed_embedding or fused_norm)):
                raise ValueError("captured TP transfer requires an eight-rank one- or two-row all-reduce")
        if not isinstance(self.traffic_matrix_bytes, (tuple, list)):
            raise TypeError("traffic_matrix_bytes must be a sequence of rows")
        matrix = self.traffic_matrix_bytes
        if matrix:
            if (self.backend != "communication_roofline"
                    or self.algorithm != "pairwise" or self.operation != "all_to_all"
                    or self.link not in ("roce", "pcie", "fpga-intra-card", "hsl") or self.topology != "fully_connected"
                    or self.direction != "collective" or self.bytes_semantics != "aggregate_input"
                    or self.ring_order or self.reduction is not None
                    or self.source_rank is not None or self.destination_rank is not None
                    or self.destination_hardware_id is not None):
                raise ValueError("traffic matrix requires one analytical direct-switch collective")
            if len(participants) < 2 or len(matrix) != len(participants):
                raise ValueError("traffic matrix must cover every collective participant")
            if any(not isinstance(row, (tuple, list)) or len(row) != len(participants)
                   for row in matrix):
                raise ValueError("traffic matrix must be square in participants order")
            if any(type(value) is not int or value < 0 for row in matrix for value in row):
                raise ValueError("traffic matrix entries must be nonnegative integer bytes")
            matrix = tuple(tuple(row) for row in matrix)
            if any(matrix[index][index] != 0 for index in range(len(participants))):
                raise ValueError("traffic matrix diagonal must be zero")
            if self.bytes <= 0 or sum(map(sum, matrix)) != self.bytes:
                raise ValueError("traffic matrix must conserve the complete positive payload")
        object.__setattr__(self, "traffic_matrix_bytes", tuple(matrix))
        if not isinstance(self.partition_bytes, (tuple, list)):
            raise TypeError("collective partition_bytes must be a list or tuple")
        partitions = tuple(self.partition_bytes)
        if any(type(value) is not int or value < 0 for value in partitions):
            raise ValueError("collective partitions must be nonnegative integer byte extents")
        if self.operation in ("all_gatherv", "reduce_scatterv"):
            if len(partitions) != len(participants) or sum(partitions) != self.bytes:
                raise ValueError("variable collective partitions must cover its complete payload in participant order")
            if self.implementation == "vllm_pynccl_ep_hidden_graph" and (
                    len(partitions) != 8 or len(set(partitions)) != 1 or partitions[0] == 0):
                raise ValueError("vLLM EP graph service requires eight equal nonempty partitions")
            if (self.backend not in ("communication_roofline", "protobridge_surrogate") or self.algorithm != "pairwise"
                    or self.topology != "fully_connected" or self.ring_order):
                raise ValueError("variable collectives require pairwise fully-connected transport")
        elif partitions:
            raise ValueError("partition_bytes applies only to variable collectives")
        object.__setattr__(self, "partition_bytes", partitions)
        if not isinstance(self.participant_nic_ids, (list, tuple)):
            raise TypeError("transfer participant_nic_ids must be a list or tuple")
        nic_ids = tuple(self.participant_nic_ids)
        if any(not isinstance(value, str) or not value.strip() or value != value.strip()
               for value in nic_ids):
            raise ValueError("transfer NIC IDs must be non-empty strings without surrounding whitespace")
        rate, delay = self.port_bandwidth_bytes_s, self.port_latency_ns
        if rate is None and delay is not None:
            raise ValueError("port latency requires explicit port bandwidth")
        if rate is not None:
            if (type(rate) not in (float, int) or not math.isfinite(rate) or rate <= 0
                    or delay is not None and (type(delay) not in (float, int) or not math.isfinite(delay) or delay < 0)):
                raise ValueError("network requires positive port bandwidth and optional nonnegative latency")
            if (self.link not in ("infiniband", "roce") or self.destination_hardware_id is not None
                    or self.implementation is not None or len(nic_ids) != len(participants) or matrix):
                raise ValueError("network port service requires one physical port per participant")
            if self.collective_node_ids:
                by_port = dict(zip(nic_ids, self.collective_node_ids, strict=True))
                if any(by_port[port] != node for port, node in zip(nic_ids, self.collective_node_ids, strict=True)):
                    raise ValueError("a shared network port cannot span multiple nodes")
            elif (self.operation != "send_recv" or self.algorithm != "send_recv"
                    or len(set(nic_ids)) != 2 or len(nic_ids) != 2):
                raise ValueError("network port service requires a point-to-point transfer across distinct ports")
        node_ib = (self.link == "infiniband" and (self.destination_hardware_id is not None or rate is not None)
            and bool(nic_ids))
        # Preserve the historical boundary: RoCE validates NIC IDs with or
        # without a traffic matrix; PCIe and intra-card require a matrix.
        if self.link == "roce" or (self.link in ("pcie", "fpga-intra-card") and matrix) or node_ib:
            protocol_port = node_ib and rate is not None and self.backend == "protobridge_surrogate"
            if ((self.backend != "communication_roofline" and not protocol_port)
                    or len(nic_ids) != len(participants) or not nic_ids):
                raise ValueError("switch transport requires an explicit port ID for every participant")
        elif nic_ids:
            raise ValueError("participant_nic_ids requires analytical RoCE, bilateral InfiniBand, or a PCIe traffic matrix")
        object.__setattr__(self, "participant_nic_ids", nic_ids)
        for name in ("source_rank", "destination_rank"):
            rank = getattr(self, name)
            if rank is not None:
                if isinstance(rank, bool) or not isinstance(rank, int):
                    raise TypeError(f"transfer {name} must be an integer or null")
                if rank < 0:
                    raise ValueError(f"transfer {name} cannot be negative")
        if not isinstance(self.ring_order, (list, tuple)):
            raise TypeError("transfer ring_order must be a list or tuple")
        ring_order = tuple(self.ring_order)
        if any(isinstance(rank, bool) or not isinstance(rank, int)
               for rank in ring_order):
            raise TypeError("transfer ring_order ranks must be integers")
        if any(rank < 0 for rank in ring_order):
            raise ValueError("transfer ring_order ranks cannot be negative")
        if len(ring_order) != len(set(ring_order)):
            raise ValueError("transfer ring_order ranks must be unique")
        object.__setattr__(self, "ring_order", ring_order)
        if self.backend_config_sha256 is not None:
            digest = self.backend_config_sha256
            if (len(digest) != 64
                    or any(character not in "0123456789abcdef"
                           for character in digest)):
                raise ValueError(
                    "transfer backend_config_sha256 must be a lowercase SHA256")


def validate_source_launches(source_launches):
    if source_launches is None:
        return
    if not isinstance(source_launches, tuple) or any(
            not isinstance(item, tuple) or len(item) != 2
            or type(item[0]) is not str or not item[0]
            or not isinstance(item[1], (LaunchConfig, PhysicalTransferConfig)) for item in source_launches):
        raise TypeError("source launches require immutable named launch/transfer descriptors")
    roles = tuple(role for role, _ in source_launches)
    if len(set(roles)) != len(roles):
        raise ValueError("source launch stage roles must be unique within a logical call")


def _immutable_mapping(values: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(values, Mapping):
        raise TypeError("expected a mapping")
    return MappingProxyType(dict(values))


NORM_INPUT_MATERIALIZATION_FIELDS = (
    "input_materialization",
    "input_outer_groups",
    "input_rows_per_group",
    "input_group_stride_elements",
    "input_row_stride_elements",
)


GROUPED_SIGMOID_LOGITS = MappingProxyType({
    "vllm_0_11_bf16_sigmoid_bias_grouped_topk": "bf16",
    "vllm_0_27_1_bf16_sigmoid_bias_grouped_topk": "bf16",
    "vllm_0_27_1_fp32_sigmoid_bias_grouped_topk": "fp32",
    "sglang_0_5_19_fp32_sigmoid_bias_grouped_topk": "fp32",
})
V3_GROUPED_TOPK_ALGORITHMS = ("vllm_0_27_1_sm90_grouped_topk_bf16", "vllm_0_27_1_sm90_grouped_topk_fp32")

# Logical FP8 quantization, including the refined Triton scale grid. No native launch is selected.
REFINED_FP8_MOE_QUANT = "vllm_0_30_triton_refined_fp32_scales"
FP8_GROUP_QUANT_PROGRAMS = ("vllm_0_27_1_group_fp8_fp32_scales", "vllm_0_30_group_fp8_fp32_scales", "pre_dispatch_group128_fp32_scales",
                            REFINED_FP8_MOE_QUANT)

# Storage width of every dtype the compute-shape contract accepts.  This is a
# physical constant of the dtype, so it is declared once and read by every
# consumer instead of being restated as a local map.
DTYPE_BYTES = {
    "fp8": 1,
    "int8": 1,
    "uint8": 1,
    "fp16": 2,
    "bf16": 2,
    "float16": 2,
    "float32": 4,
    "fp32": 4,
    "int32": 4,
    "int64": 8,
    "bool": 1,
}


def _normalize_compute_shape(kind: KernelType, variant: str,
                             dtype: str,
                             shape: Mapping[str, int],
                             attributes: Mapping[str, Any]
                             ) -> Mapping[str, int]:
    normalized = dict(shape)
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unsupported compute dtype: {dtype!r}")
    expected_dtype_bytes = DTYPE_BYTES[dtype]
    if ("dtype_bytes" in normalized
            and normalized["dtype_bytes"] != expected_dtype_bytes):
        raise ValueError(
            f"shape dtype_bytes={normalized['dtype_bytes']} disagrees with "
            f"dtype {dtype!r}")
    # dtype_bytes is derived from the required dtype contract.  A supplied
    # copy is only a consistency assertion; omission never selects behavior.
    normalized["dtype_bytes"] = expected_dtype_bytes
    if variant == "projected_attention_path":
        return normalized
    if kind is KernelType.KV_CACHE and variant == "paged_kv_cache":
        has_elements = "elements" in normalized
        has_element_count = "element_count" in normalized
        if has_elements and has_element_count:
            if normalized["elements"] != normalized["element_count"]:
                raise ValueError(
                    "KV_CACHE/paged_kv_cache elements and "
                    "element_count disagree")
        elif has_elements:
            normalized["element_count"] = normalized["elements"]
        elif has_element_count:
            normalized["elements"] = normalized["element_count"]
        structured_fields = ("seq_len", "num_kv_heads", "head_dim")
        present = {name for name in structured_fields if name in normalized}
        if present and present != set(structured_fields):
            missing = set(structured_fields) - present
            raise ValueError(
                "KV_CACHE/paged_kv_cache has a partial structured "
                f"shape; missing {sorted(missing)}")
        if present:
            structured_count = math.prod(
                normalized[name] for name in structured_fields)
            if ("element_count" in normalized
                    and normalized["element_count"] != structured_count):
                raise ValueError(
                    "KV_CACHE/paged_kv_cache element_count "
                    f"{normalized['element_count']} disagrees with "
                    f"structured shape count {structured_count}")
            normalized["element_count"] = structured_count
            normalized["elements"] = structured_count
    elif kind is KernelType.VECTOR:
        if variant == "fa3_prepare_varlen":
            if set(normalized) != {"batch", "dtype_bytes"}:
                raise ValueError("VECTOR/fa3_prepare_varlen requires only batch")
        elif variant == "flash_mla_metadata":
            fields = {
                "batch", "kv_block_count", "scheduler_partitions",
                "scheduler_metadata_ints", "split_metadata_ints",
                "scheduler_segment_count",
                "scheduler_worker_run_count",
            }
            unknown = set(normalized) - fields - {"dtype_bytes"}
            if unknown:
                raise ValueError(
                    "VECTOR/flash_mla_metadata has unknown shape fields: "
                    f"{sorted(unknown)}")
            if fields.issubset(normalized):
                if (normalized["scheduler_metadata_ints"]
                        != 8 * normalized["scheduler_partitions"]):
                    raise ValueError(
                        "VECTOR/flash_mla_metadata scheduler_metadata_ints "
                        "must equal 8 * scheduler_partitions")
                if (normalized["split_metadata_ints"]
                        != normalized["batch"] + 1):
                    raise ValueError(
                        "VECTOR/flash_mla_metadata split_metadata_ints must "
                        "equal batch + 1")
                if normalized["kv_block_count"] < normalized["batch"]:
                    raise ValueError(
                        "VECTOR/flash_mla_metadata kv_block_count cannot be "
                        "smaller than batch")
                if (normalized["scheduler_segment_count"]
                        < normalized["batch"]):
                    raise ValueError(
                        "VECTOR/flash_mla_metadata scheduler_segment_count "
                        "cannot be smaller than batch")
                if (normalized["scheduler_worker_run_count"] > normalized[
                        "scheduler_segment_count"]
                        or normalized["scheduler_worker_run_count"]
                        > normalized["scheduler_partitions"]):
                    raise ValueError(
                        "VECTOR/flash_mla_metadata worker runs cannot exceed "
                        "the segment or partition count")
        if variant in ("rmsnorm", "add_rmsnorm"):
            has_rows = "rows" in normalized
            has_tokens = "tok" in normalized
            if has_rows and has_tokens:
                if normalized["rows"] != normalized["tok"]:
                    raise ValueError("VECTOR normalization rows and tok disagree")
            elif has_rows:
                normalized["tok"] = normalized["rows"]
            elif has_tokens:
                normalized["rows"] = normalized["tok"]
        if variant == "qkv_rmsnorm_rope":
            fields = {
                "seq_len", "num_query_heads", "num_kv_heads", "head_dim",
                "rotary_dim",
            }
            present = fields & set(normalized)
            if present and present != fields:
                raise ValueError(
                    "VECTOR/qkv_rmsnorm_rope has a partial structured shape; "
                    f"missing {sorted(fields - present)}")
            if present:
                if normalized["rotary_dim"] > normalized["head_dim"]:
                    raise ValueError(
                        "VECTOR/qkv_rmsnorm_rope rotary_dim cannot exceed "
                        "head_dim")
                if normalized["rotary_dim"] % 2:
                    raise ValueError(
                        "VECTOR/qkv_rmsnorm_rope rotary_dim must be even")
                total_heads = (
                    normalized["num_query_heads"]
                    + 2 * normalized["num_kv_heads"])
                structured_count = (
                    normalized["seq_len"] * total_heads
                    * normalized["head_dim"])
                if ("element_count" in normalized
                        and normalized["element_count"] != structured_count):
                    raise ValueError(
                        "VECTOR/qkv_rmsnorm_rope element_count disagrees "
                        "with the structured QKV extent")
                normalized["element_count"] = structured_count
                normalized["elements"] = structured_count
        has_elements = "elements" in normalized
        has_element_count = "element_count" in normalized
        if has_elements and has_element_count:
            if normalized["elements"] != normalized["element_count"]:
                raise ValueError("VECTOR elements and element_count disagree")
        elif has_elements:
            normalized["element_count"] = normalized["elements"]
        elif has_element_count:
            normalized["elements"] = normalized["element_count"]
        structured_fields = {
            "rotary": (
                "seq_len", "num_query_heads", "num_kv_heads", "head_dim"),
            "rope": (
                "seq_len", "num_query_heads", "num_kv_heads", "head_dim",
                "rotary_dim"),
            "activation": ("tok", "intermediate"),
            "silu": ("tok", "intermediate"),
        }
        if variant in structured_fields:
            fields = structured_fields[variant]
            present = {name for name in fields if name in normalized}
            if present and present != set(fields):
                missing = set(fields) - present
                raise ValueError(
                    f"VECTOR/{variant} has a partial structured shape; "
                    f"missing {sorted(missing)}")
            if present:
                if variant == "rotary":
                    structured_count = (
                        normalized["seq_len"]
                        * (normalized["num_query_heads"]
                           + normalized["num_kv_heads"])
                        * normalized["head_dim"]
                    )
                elif variant == "rope":
                    rotary_dim = normalized["rotary_dim"]
                    if rotary_dim > normalized["head_dim"]:
                        raise ValueError(
                            "VECTOR/rope rotary_dim cannot exceed head_dim")
                    if rotary_dim % 2:
                        raise ValueError(
                            "VECTOR/rope rotary_dim must be even")
                    key_heads = (
                        normalized["num_kv_heads"]
                        if attributes["key_present"] else 0)
                    structured_count = (
                        normalized["seq_len"]
                        * (normalized["num_query_heads"] + key_heads)
                        * rotary_dim
                    )
                elif variant in ("activation", "silu"):
                    structured_count = math.prod(
                        normalized[name] for name in fields)
                else:
                    raise ValueError(
                        f"unhandled structured VECTOR variant: {variant!r}")
                if ("element_count" in normalized
                        and normalized["element_count"] != structured_count):
                    raise ValueError(
                        f"VECTOR/{variant} element_count "
                        f"{normalized['element_count']} disagrees with structured "
                        f"shape count {structured_count}")
                normalized["element_count"] = structured_count
                normalized["elements"] = structured_count
    elif kind in (
            KernelType.GEMM, KernelType.FLASH_ATTN, KernelType.EAGER_ATTN,
            KernelType.SPARSE_ATTN_INDEXER, KernelType.SPARSE_ATTN,
            KernelType.KV_CACHE, KernelType.FUSED_MOE,
            KernelType.UNFUSED_MOE):
        pass
    else:
        raise ValueError(f"unhandled compute shape kind: {kind.value}")
    return normalized


_COMPUTE_VARIANTS = {
    KernelType.GEMM: {"gemm", "gemv", "batched_gemm", "moe_router", "kimi_k3_nope_bmm"},
    KernelType.FLASH_ATTN: {
        "prefill", "decode", "combine", "split_combine",
        "mla_prefill", "mla_decode", "mla_absorbed_prefill", "kimi_k3_nope_context_attention"},
    KernelType.EAGER_ATTN: {"decomposed"},
    KernelType.SPARSE_ATTN_INDEXER: {
        "dsa_indexer_prefill", "dsa_indexer_decode",
        "dsa_indexer_mixed", "dsa_index_reuse",
        "dsv4_indexer_prefill", "dsv4_indexer_decode"},
    KernelType.SPARSE_ATTN: {
        "dsa_sparse_prefill", "dsa_sparse_decode", "dsa_sparse_mixed",
        "dsv4_sparse_prefill", "dsv4_sparse_decode"},
    KernelType.KV_CACHE: {
        "paged_kv_cache", "mla_kv_cache", "dsa_fp8_index_cache",
        "dsv4_compressed_state_cache", "dsv4_compressor_state_cache",
        "dsv4_qnorm_rope_kv_insert"},
    KernelType.FUSED_MOE: {"w1", "w2", "routed_experts", "kimi_k3_marlin_experts"},
    KernelType.UNFUSED_MOE: {"decomposed"},
    KernelType.VECTOR: {
        "vllm_attention_state_merge",
        "dsv4_moe_route", "dsv32_moe_route", "kimi_moe_route", "kimi_k3_moe_route", "kimi_k3_attn_res", "kimi_k3_situ", "kimi_k3_kda_decode", "kimi_k3_kda_prefill", "kimi_k3_kda_mixed", "kimi_k3_kda_context_prefill", "kimi_k3_nope_prefill",
        "dsv41_save_compress_norm", "dsv4_short_context_topk", "vllm_embedding_id_widen", "vllm_masked_embedding", "kimi_k3_nope_decode", "kimi_k3_nope_mixed", "kimi_k3_nope_context", "vllm_plain_greedy_sample", "vllm_mtp_position_mask", "vllm_mtp_eager",
        "rmsnorm", "add_rmsnorm", "layernorm", "mla_rope", "elementwise",
        "elementwise_pytorch_vec4", "rotary", "rope",
        "dsv4_inv_rope_fp8_quant", "dsv4_indexer_q_rope_quant",
        "activation", "silu", "reduce", "gather", "softmax", "vocab_parallel_embedding", "vllm_logits_row_select", "vllm_logits_fp32_cast", "vllm_logits_gather_reorder", "vllm_rejection_logits_materialize",
        "dsv32_draft_argmax", "dsv32_draft_id_cast", "dsv32_draft_row_select", "dsv32_draft_buffer_copy", "dsv32_draft_token_stack", "dsv32_draft_id_scatter", "dsv32_draft_prepare_next_ids", "dsv32_draft_prepare_sample_indices", "dsv32_draft_seq_rollback", "dsv32_draft_step_metadata",
            "qkv_rmsnorm_rope",
            "gemm_reduce", "gemm_elementwise", "flash_mla_metadata", "fa3_prepare_varlen",
            "fp8_group_quant",
            "moe_swiglu",
            "moe_init_routing", "moe_init_routing_v2",
            "moe_init_routing_v3", "moe_finalize_routing",
            "moe_compute_expert_tokens", "moe_transpose", "moe_cast",
            "moe_range", "moe_topk", "moe_softmax", "moe_gating",
            "moe_gating_topk", "moe_abs", "moe_token_unpermute",
        "moe_act_and_mul", "moe_silu", "moe_mul", "moe_sum",
        "moe_align",
        "moe_align_opt_128", "moe_align_small_batch",
        "moe_count_and_sort", "moe_reduce", "moe_fill",
        "moe_routing_weight_norm", "moe_routing_weight_scale",
        "moe_routed_id_extent", "moe_expert_map_lookup",
        "moe_router_logit_cast", "moe_routed_id_widen",
        "moe_enable_if",
        "dsv32_fused_norm_rope", "dsv32_fused_q", "dsv4_q_kv_rmsnorm", "dsv4_mtp_input_norm", "dsv32_eh_norm", "dsv32_embed_eh_norm", "dsv32_embed_norm",
        "mhc_pre", "mhc_post_pre", "mhc_prenorm", "mhc_prenorm_broadcast", "mhc_post_prenorm",
        "mhc_pre_norm", "mhc_pre_norm_broadcast", "mhc_post", "hc_head",
    },
}


def kernel_variants(kind: KernelType) -> frozenset[str]:
    """Return canonical named compute semantics admitted by KernelSpec."""
    if kind not in _COMPUTE_VARIANTS:
        return frozenset()
    variants = frozenset(_COMPUTE_VARIANTS[kind])
    if kind in (KernelType.FLASH_ATTN, KernelType.SPARSE_ATTN,
                KernelType.SPARSE_ATTN_INDEXER, KernelType.VECTOR):
        return variants | {"projected_attention_path"}
    return variants


def _require_shape_fields(kind: KernelType, variant: str,
                          shape: Mapping[str, int]) -> None:
    if variant == "projected_attention_path":
        from astermind.engine.compute.uni3sim.src.kernel.predictors.projected_attention import validate_shape
        validate_shape(shape)
        return
    if variant not in kernel_variants(kind):
        raise ValueError(f"unknown {kind.value} variant: {variant!r}")

    required = {
        KernelType.GEMM: {"b", "m", "n", "k"},
        KernelType.FLASH_ATTN: {
            "batch", "q_len", "kv_len", "head_dim",
            "num_query_heads", "num_kv_heads"},
        KernelType.EAGER_ATTN: {
            "batch", "q_len", "kv_len", "head_dim",
            "num_query_heads", "num_kv_heads"},
        KernelType.SPARSE_ATTN: {
            "batch", "q_len", "kv_len", "num_query_heads",
            "qk_head_dim", "v_head_dim", "topk"},
        KernelType.FUSED_MOE: {
            "tokens", "experts", "topk", "hidden", "intermediate"},
        KernelType.UNFUSED_MOE: {
            "tokens", "experts", "topk", "hidden", "intermediate"},
    }
    if kind is KernelType.FLASH_ATTN and variant in (
            "mla_prefill", "mla_decode", "mla_absorbed_prefill", "kimi_k3_nope_context_attention"):
        missing = {
            "batch", "q_len", "kv_len", "num_query_heads",
            "qk_head_dim", "v_head_dim", "kv_lora_rank",
        } - set(shape)
    elif (kind is KernelType.SPARSE_ATTN_INDEXER
          and variant == "dsa_index_reuse"):
        missing = {"element_count"} - set(shape)
    elif (kind is KernelType.SPARSE_ATTN_INDEXER
          and variant in ("dsv4_indexer_prefill", "dsv4_indexer_decode")):
        missing = {
            "batch", "q_len", "kv_len", "num_query_heads", "head_dim",
            "topk", "compress_ratio",
        } - set(shape)
    elif kind is KernelType.SPARSE_ATTN_INDEXER:
        missing = {
            "batch", "q_len", "kv_len", "num_query_heads", "head_dim",
            "topk",
        } - set(shape)
    elif (kind is KernelType.SPARSE_ATTN
          and variant in ("dsv4_sparse_prefill", "dsv4_sparse_decode")):
        missing = {
            "batch", "q_len", "kv_len", "num_query_heads",
            "qk_head_dim", "v_head_dim", "topk", "window_size",
            "compress_ratio", "compressed_state_bytes", "swa_token_bytes",
        } - set(shape)
    elif (kind is KernelType.KV_CACHE
          and variant == "paged_kv_cache"):
        missing = {
            "element_count", "seq_len", "num_kv_heads", "head_dim",
        } - set(shape)
    elif kind is KernelType.KV_CACHE and variant == "mla_kv_cache":
        missing = {"element_count", "seq_len", "compressed_dim"} - set(shape)
    elif (kind is KernelType.KV_CACHE
          and variant == "dsa_fp8_index_cache"):
        missing = {
            "element_count", "seq_len", "key_dim",
            "scale_bytes_per_token",
        } - set(shape)
    elif (kind is KernelType.KV_CACHE
          and variant == "dsv4_compressed_state_cache"):
        missing = {
            "element_count", "seq_len", "compress_ratio", "state_bytes",
        } - set(shape)
    elif (kind is KernelType.KV_CACHE
          and variant == "dsv4_qnorm_rope_kv_insert"):
        missing = {
            "element_count", "seq_len", "num_query_heads",
            "padded_query_heads", "head_dim", "rope_dim",
            "cache_token_bytes",
        } - set(shape)
    elif (kind is KernelType.KV_CACHE
          and variant == "dsv4_compressor_state_cache"):
        missing = {
            "element_count", "seq_len", "state_bytes",
        } - set(shape)
    elif kind in required:
        missing = required[kind] - set(shape)
    elif kind is KernelType.VECTOR and variant in (
            "rmsnorm", "add_rmsnorm", "layernorm"):
        missing = {"hidden", "rows"} - set(shape)
    elif kind is KernelType.VECTOR and variant == "mla_rope":
        missing = {
            "element_count", "seq_len", "num_query_heads",
            "num_key_heads", "head_dim",
        } - set(shape)
    elif kind is KernelType.VECTOR and variant == "dsv41_save_compress_norm":
        missing = {"element_count", "rows", "hidden", "batch", "compress_ratio"} - set(shape)
    elif kind is KernelType.VECTOR and variant == "dsv4_short_context_topk":
        missing = {"element_count", "seq_len", "topk_capacity", "compress_ratio"} - set(shape)
    elif kind is KernelType.VECTOR and variant in (
            "dsv32_draft_argmax", "dsv32_draft_id_cast", "dsv32_draft_row_select", "dsv32_draft_buffer_copy", "dsv32_draft_token_stack", "dsv32_draft_id_scatter", "dsv32_draft_prepare_next_ids", "dsv32_draft_prepare_sample_indices", "dsv32_draft_seq_rollback", "dsv32_draft_step_metadata"):
        required = {"element_count", "rows", "dtype_bytes"}
        if variant == "dsv32_draft_argmax":
            required.add("vocab")
        elif variant == "dsv32_draft_token_stack":
            required.add("proposal_depth")
        elif variant == "dsv32_draft_id_scatter":
            required.add("destination_rows")
        elif variant == "dsv32_draft_prepare_next_ids":
            required.add("sampled_width")
        elif variant == "dsv32_draft_step_metadata":
            required.add("input_batch_size")
        elif variant in ("dsv32_draft_row_select", "dsv32_draft_buffer_copy"):
            required.add("hidden")
            if variant == "dsv32_draft_row_select":
                required.add("source_rows")
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("draft sampling has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "vllm_rejection_logits_materialize":
        required = {"element_count", "rows", "vocab", "source_rows", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("rejection materialization has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "vllm_plain_greedy_sample":
        required = {"element_count", "rows", "vocab", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("plain greedy sampling has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "vllm_embedding_id_widen":
        required = {"element_count", "rows", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("embedding ID widen has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "vllm_masked_embedding":
        required = {"element_count", "rows", "hidden", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("masked embedding has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "vllm_attention_state_merge":
        required = {"element_count", "rows", "heads", "head_dim", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("attention state merge has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_nope_context":
        required = {"element_count", "rows", "heads", "q_lora_rank", "kv_lora_rank", "context_rows", "block_size", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("K3 context vector has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant in K3_NOPE_VARIANTS:
        required = {"element_count", "rows", "heads", "q_lora_rank", "kv_lora_rank", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("K3 NoPE prefill has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant in ("kimi_k3_kda_prefill", "kimi_k3_kda_mixed", "kimi_k3_kda_context_prefill"):
        required = {"element_count", "rows", "heads", "head_dim", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("K3 KDA prefill has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_kda_decode":
        required = {"element_count", "rows", "heads", "head_dim", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("K3 KDA decode has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_situ":
        required = {"element_count", "rows", "intermediate", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("K3 SiTU has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_attn_res":
        required = {"element_count", "rows", "hidden", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("K3 attention residual has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "vllm_mtp_eager":
        required = {"element_count", "rows", "width", "source_rows", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("MTP eager operation has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "vllm_mtp_position_mask":
        required = {"element_count", "rows", "hidden", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("MTP position mask has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "vllm_logits_gather_reorder":
        required = {"element_count", "rows", "vocab", "tensor_parallel_size", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("logits gather reorder has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "vllm_logits_fp32_cast":
        required = {"element_count", "rows", "vocab", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("target logits cast has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "vllm_logits_row_select":
        required = {"element_count", "rows", "hidden", "source_rows", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("target logits row selection has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "vocab_parallel_embedding":
        required = {"element_count", "rows", "hidden", "input_id_bytes", "dtype_bytes"}
        missing = required - set(shape)
        if set(shape) - required - {"elements"}:
            raise ValueError("vocab embedding has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant in ("dsv4_moe_route", "dsv32_moe_route", "kimi_moe_route", "kimi_k3_moe_route"):
        missing = {"element_count", "rows", "experts", "topk"} - set(shape)
    elif kind is KernelType.VECTOR and variant in ("dsv4_inv_rope_fp8_quant", "dsv4_indexer_q_rope_quant"):
        missing = {
            "element_count", "seq_len", "num_query_heads",
            "head_dim", "rope_dim",
        } - set(shape)
    elif kind is KernelType.VECTOR and variant == "rope":
        missing = {
            "seq_len", "num_query_heads", "num_kv_heads", "head_dim",
            "rotary_dim", "element_count",
        } - set(shape)
    elif kind is KernelType.VECTOR and variant == "qkv_rmsnorm_rope":
        missing = {
            "seq_len", "num_query_heads", "num_kv_heads", "head_dim",
            "rotary_dim", "element_count",
        } - set(shape)
    elif variant in (
            "elementwise", "elementwise_pytorch_vec4",
            "rotary", "activation", "silu",
            "reduce", "gather", "softmax",
            "gemm_reduce", "gemm_elementwise", "fp8_group_quant"):
        missing = {"element_count"} - set(shape)
    elif kind is KernelType.VECTOR and variant == "fa3_prepare_varlen":
        missing = {"batch"} - set(shape)
    elif variant == "flash_mla_metadata":
        missing = {
            "batch", "kv_block_count", "scheduler_partitions",
            "scheduler_metadata_ints", "split_metadata_ints",
            "scheduler_segment_count",
            "scheduler_worker_run_count",
        } - set(shape)
    elif kind is KernelType.VECTOR and variant in ("dsv32_fused_norm_rope", "dsv32_fused_q"):
        required = {"rows", "rope_dim", "index_dim", "dtype_bytes",
                    "position_bytes", "rope_cache_bytes"}
        if variant == "dsv32_fused_norm_rope":
            required |= {"q_hidden", "kv_hidden", "topk", "slot_bytes", "index_affine_bytes"}
        else:
            required |= {"q_heads", "index_heads", "index_weight_bytes", "q_scale_bytes"}
        missing = required - set(shape)
        if set(shape) - required:
            raise ValueError("V32 target fusion has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "dsv32_embed_norm":
        required = {"rows", "hidden", "dtype_bytes", "input_id_bytes"}
        missing = required - set(shape)
        if set(shape) - required:
            raise ValueError("V32 target embedding norm has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant in ("dsv32_eh_norm", "dsv32_embed_eh_norm"):
        required = {"rows", "hidden", "dtype_bytes", "position_bytes"}
        if variant == "dsv32_embed_eh_norm":
            required.add("input_id_bytes")
        missing = required - set(shape)
        if set(shape) - required:
            raise ValueError("V32 MTP input norm has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "dsv4_mtp_input_norm":
        required = {"rows", "hidden", "hc_mult", "dtype_bytes", "position_bytes"}
        missing = required - set(shape)
        if set(shape) - required:
            raise ValueError("V4 MTP input norm has unexpected shape fields")
    elif kind is KernelType.VECTOR and variant == "dsv4_q_kv_rmsnorm":
        missing = {"rows", "q_hidden", "kv_hidden"} - set(shape)
    elif kind is KernelType.VECTOR and variant in (
            "mhc_pre", "mhc_post_pre", "mhc_prenorm", "mhc_prenorm_broadcast", "mhc_post_prenorm",
            "mhc_pre_norm", "mhc_pre_norm_broadcast", "mhc_post", "hc_head"):
        required_mhc = {"element_count", "hidden", "hc_mult", "dtype_bytes"}
        if variant in (
                "mhc_prenorm", "mhc_prenorm_broadcast", "mhc_post_prenorm",
                "mhc_pre_norm", "mhc_pre_norm_broadcast"):
            required_mhc.add("n_splits")
        if variant == "mhc_post_prenorm":
            required_mhc.add("tile_n")
        if variant in ("mhc_pre_norm", "mhc_pre_norm_broadcast"):
            required_mhc.add("sinkhorn_iters")
        missing = required_mhc - set(shape)
        if set(shape) - required_mhc - {"elements"}:
            raise ValueError(f"VECTOR/{variant} unexpected mHC shape fields")
    elif variant.startswith("moe_"):
        missing = {
            "tokens", "experts", "topk", "hidden", "intermediate"
        } - set(shape)
    else:
        raise ValueError(
            f"unhandled {kind.value} shape contract for {variant!r}")
    if missing:
        raise ValueError(
            f"{kind.value}/{variant} missing shape fields: {sorted(missing)}")
    exact_shapes = {
        (KernelType.GEMM, "batched_gemm"):
            {"b", "m", "n", "k", "dtype_bytes"},
        (KernelType.GEMM, "moe_router"):
            {"b", "m", "n", "k", "dtype_bytes"},
        (KernelType.FLASH_ATTN, "mla_prefill"): {
            "batch", "q_len", "kv_len", "num_query_heads",
            "qk_head_dim", "v_head_dim", "kv_lora_rank", "dtype_bytes",
        },
        (KernelType.FLASH_ATTN, "kimi_k3_nope_context_attention"): {
            "batch", "q_len", "kv_len", "num_query_heads", "qk_head_dim",
            "v_head_dim", "kv_lora_rank", "dtype_bytes",
        },
        (KernelType.FLASH_ATTN, "mla_decode"): {
            "batch", "q_len", "kv_len", "num_query_heads",
            "qk_head_dim", "v_head_dim", "kv_lora_rank", "dtype_bytes",
        },
        (KernelType.FLASH_ATTN, "mla_absorbed_prefill"): {
            "batch", "q_len", "kv_len", "num_query_heads",
            "qk_head_dim", "v_head_dim", "kv_lora_rank", "dtype_bytes",
        },
        (KernelType.SPARSE_ATTN_INDEXER, "dsa_indexer_prefill"): {
            "batch", "q_len", "kv_len", "num_query_heads", "head_dim",
            "topk", "dtype_bytes",
        },
        (KernelType.SPARSE_ATTN_INDEXER, "dsa_indexer_decode"): {
            "batch", "q_len", "kv_len", "num_query_heads", "head_dim",
            "topk", "dtype_bytes",
        },
        (KernelType.SPARSE_ATTN_INDEXER, "dsa_indexer_mixed"): {
            "batch", "q_len", "kv_len", "num_query_heads", "head_dim",
            "topk", "dtype_bytes",
        },
        (KernelType.SPARSE_ATTN_INDEXER, "dsa_index_reuse"):
            {"element_count", "dtype_bytes"},
        (KernelType.SPARSE_ATTN_INDEXER, "dsv4_indexer_prefill"): {
            "batch", "q_len", "kv_len", "num_query_heads", "head_dim",
            "topk", "compress_ratio", "dtype_bytes",
        },
        (KernelType.SPARSE_ATTN_INDEXER, "dsv4_indexer_decode"): {
            "batch", "q_len", "kv_len", "num_query_heads", "head_dim",
            "topk", "compress_ratio", "dtype_bytes",
        },
        (KernelType.SPARSE_ATTN, "dsa_sparse_prefill"): {
            "batch", "q_len", "kv_len", "num_query_heads",
            "qk_head_dim", "v_head_dim", "topk", "dtype_bytes",
        },
        (KernelType.SPARSE_ATTN, "dsa_sparse_decode"): {
            "batch", "q_len", "kv_len", "num_query_heads",
            "qk_head_dim", "v_head_dim", "topk", "dtype_bytes",
        },
        (KernelType.SPARSE_ATTN, "dsv4_sparse_prefill"): {
            "batch", "q_len", "kv_len", "num_query_heads",
            "qk_head_dim", "v_head_dim", "topk", "window_size",
            "compress_ratio", "compressed_state_bytes", "swa_token_bytes",
            "dtype_bytes",
        },
        (KernelType.SPARSE_ATTN, "dsv4_sparse_decode"): {
            "batch", "q_len", "kv_len", "num_query_heads",
            "qk_head_dim", "v_head_dim", "topk", "window_size",
            "compress_ratio", "compressed_state_bytes", "swa_token_bytes",
            "dtype_bytes",
        },
        (KernelType.KV_CACHE, "mla_kv_cache"): {
            "element_count", "seq_len", "compressed_dim", "cache_token_bytes",
            "scale_bytes_per_token", "dtype_bytes",
        },
        (KernelType.KV_CACHE, "paged_kv_cache"): {
            "element_count", "elements", "seq_len", "num_kv_heads",
            "head_dim", "dtype_bytes",
        },
        (KernelType.KV_CACHE, "dsa_fp8_index_cache"): {
            "element_count", "seq_len", "key_dim", "scale_bytes_per_token",
            "dtype_bytes",
        },
        (KernelType.KV_CACHE, "dsv4_compressed_state_cache"): {
            "element_count", "seq_len", "compress_ratio", "state_bytes",
            "dtype_bytes",
        },
        (KernelType.KV_CACHE, "dsv4_qnorm_rope_kv_insert"): {
            "element_count", "seq_len", "num_query_heads",
            "padded_query_heads", "head_dim", "rope_dim",
            "cache_token_bytes", "dtype_bytes",
        },
        (KernelType.KV_CACHE, "dsv4_compressor_state_cache"): {
            "element_count", "seq_len", "state_bytes", "dtype_bytes",
        },
        (KernelType.FUSED_MOE, "routed_experts"): {
            "tokens", "experts", "topk", "hidden", "intermediate",
            "dtype_bytes",
        },
        (KernelType.FUSED_MOE, "kimi_k3_marlin_experts"): {
            "tokens", "experts", "topk", "hidden", "intermediate", "dtype_bytes",
        },
        (KernelType.VECTOR, "dsv4_q_kv_rmsnorm"): {
            "rows", "q_hidden", "kv_hidden", "dtype_bytes",
        },
        (KernelType.VECTOR, "dsv41_save_compress_norm"): {
            "element_count", "elements", "rows", "hidden", "batch", "compress_ratio", "dtype_bytes"},
        (KernelType.VECTOR, "dsv4_short_context_topk"): {
            "element_count", "elements", "seq_len", "topk_capacity", "compress_ratio", "dtype_bytes"},
        (KernelType.VECTOR, "dsv32_moe_route"): {
            "element_count", "elements", "rows", "experts", "topk", "dtype_bytes"},
        (KernelType.VECTOR, "kimi_moe_route"): {
            "element_count", "elements", "rows", "experts", "topk", "dtype_bytes"},
        (KernelType.VECTOR, "kimi_k3_moe_route"): {
            "element_count", "elements", "rows", "experts", "topk", "dtype_bytes"},
        (KernelType.VECTOR, "dsv4_moe_route"): {
            "element_count", "elements", "rows", "experts", "topk", "dtype_bytes"},
        (KernelType.VECTOR, "layernorm"):
            {"rows", "hidden", "dtype_bytes"},
        (KernelType.VECTOR, "mla_rope"): {
            "element_count", "elements", "seq_len", "num_query_heads",
            "num_key_heads", "head_dim", "dtype_bytes",
        },
        (KernelType.VECTOR, "dsv4_inv_rope_fp8_quant"): {
            "element_count", "elements", "seq_len", "num_query_heads",
            "head_dim", "rope_dim", "dtype_bytes",
        },
        (KernelType.VECTOR, "dsv4_indexer_q_rope_quant"): {
            "element_count", "elements", "seq_len", "num_query_heads",
            "head_dim", "rope_dim", "dtype_bytes",
        },
        (KernelType.VECTOR, "qkv_rmsnorm_rope"): {
            "element_count", "elements", "seq_len", "num_query_heads",
            "num_kv_heads", "head_dim", "rotary_dim", "dtype_bytes",
        },
    }
    key = (kind, variant)
    if key in exact_shapes:
        unknown = set(shape) - exact_shapes[key]
        if unknown:
            raise ValueError(
                f"{kind.value}/{variant} unknown shape fields: "
                f"{sorted(unknown)}")


def fa3_logical_decode_shape(shape, attributes):
    """Validate the captured zero tail before projecting the real Q1 requests."""
    if attributes["source_program"] != "vllm_0_30_fa3_gqa_full_decode":
        raise ValueError("expected the vLLM 0.30 FA3 FULL decode source")
    source = dict(attributes)
    _normalize_request_lengths("FLASH_ATTN", source, shape)
    return {**shape, "batch": len(source["q_lens"])}


def _normalize_request_lengths(
    owner: str,
    normalized: dict[str, Any],
    shape: Mapping[str, int],
    *,
    mla_context_combine: bool = False,
) -> None:
    ascend_fia = ("mathematical_program" in normalized
        and normalized["mathematical_program"] == "ascend_0_18_full_fia_softmax_v1")
    native_split_fuse = ("source_program" in normalized
        and normalized["source_program"] == "ascend_0_18_full_fia_split_fuse")
    sparse_fa3 = ("source_program" in normalized
        and normalized["source_program"] == "vllm_0_30_fa3_sparse_mla")
    full_decode_fa3 = (owner == "FLASH_ATTN" and "source_program" in normalized
        and normalized["source_program"] == "vllm_0_30_fa3_gqa_full_decode")
    if full_decode_fa3:
        fields = {"q_lens", "kv_lens", "model_input_q_lens", "model_input_kv_lens",
            "graph_runtime_mode", "graph_model_input_tokens"}
        if not fields.issubset(normalized):
            raise ValueError("FA3 FULL decode requires complete real and physical request metadata")
        if normalized["graph_runtime_mode"] != "FULL":
            raise ValueError("FA3 FULL decode requires its actual FULL runtime mode")
        physical_rows = normalized["graph_model_input_tokens"]
        if type(physical_rows) is not int or physical_rows <= 0:
            raise ValueError("FA3 FULL decode physical Q/O rows must be a positive integer")
        for name in ("q_lens", "kv_lens", "model_input_q_lens", "model_input_kv_lens"):
            raw = normalized[name]
            if not isinstance(raw, (list, tuple)):
                raise TypeError("FA3 FULL decode " + name + " must be a list or tuple")
            values = tuple(raw)
            minimum = 0 if name.startswith("model_input_") else 1
            if (not values or any(type(value) is not int or value < minimum for value in values)):
                raise ValueError("FA3 FULL decode " + name + " has invalid request lengths")
            normalized[name] = values
        real_q, real_kv = normalized["q_lens"], normalized["kv_lens"]
        model_q, model_kv = normalized["model_input_q_lens"], normalized["model_input_kv_lens"]
        real_count, padded_count = len(real_q), shape["batch"]
        if (len(real_kv) != real_count or any(length != 1 for length in real_q)
                or len(model_q) != padded_count or len(model_kv) != padded_count
                or not real_count <= padded_count <= physical_rows
                or physical_rows < sum(real_q)
                or model_q[:real_count] != real_q or model_kv[:real_count] != real_kv
                or any(model_q[real_count:]) or any(model_kv[real_count:])
                or max(model_q) != shape["q_len"] or max(model_kv) != shape["kv_len"]):
            raise ValueError("FA3 FULL decode must preserve real requests, zero request tails and independent physical Q/O rows")
        # GPUModelRunner repeats the last real cuQ endpoint for every padding
        # request. Its final endpoint need not cover all padded Q/O storage.
        return
    model_input_names = {"model_input_q_lens", "model_input_kv_lens"}
    present_model_input_names = model_input_names & set(normalized)
    if present_model_input_names:
        if (present_model_input_names != model_input_names
                or "graph_runtime_mode" not in normalized):
            raise ValueError(
                f"{owner} graph attention domains must be complete: "
                f"present={sorted(present_model_input_names | ({'graph_runtime_mode'} & set(normalized)))}")
        graph_runtime_mode = normalized["graph_runtime_mode"]
        if graph_runtime_mode not in ("NONE", "FULL", "PIECEWISE"):
            raise ValueError(
                f"{owner} graph_runtime_mode is invalid: "
                f"{graph_runtime_mode!r}")
        for name in ("q_lens", "kv_lens"):
            raw_lengths = normalized[name]
            if not isinstance(raw_lengths, (list, tuple)):
                raise TypeError(f"{owner} {name} must be a list or tuple")
            lengths = tuple(raw_lengths)
            if not lengths:
                raise ValueError(f"{owner} {name} cannot be empty")
            if any(isinstance(value, bool) or not isinstance(value, int)
                   or value <= 0 for value in lengths):
                raise ValueError(
                    f"{owner} {name} must contain positive integers")
            maximum_field = "q_len" if name == "q_lens" else "kv_len"
            if max(lengths) > shape[maximum_field]:
                raise ValueError(
                    f"{owner} {name} exceeds model-input "
                    f"{maximum_field}")
            normalized[name] = lengths
        if len(normalized["q_lens"]) != len(normalized["kv_lens"]):
            raise ValueError(f"{owner} logical request lengths must align")
        if any(request_query > request_kv for request_query, request_kv in zip(
                normalized["q_lens"], normalized["kv_lens"])):
            raise ValueError(
                f"{owner} logical request requires q_lens <= kv_lens")
        for name, maximum_field in (
                ("model_input_q_lens", "q_len"),
                ("model_input_kv_lens", "kv_len")):
            raw_lengths = normalized[name]
            if not isinstance(raw_lengths, (list, tuple)):
                raise TypeError(f"{owner} {name} must be a list or tuple")
            lengths = tuple(raw_lengths)
            if len(lengths) != shape["batch"]:
                raise ValueError(
                    f"{owner} {name} must contain one value per model-input "
                    f"request: expected={shape['batch']}, actual={len(lengths)}")
            minimum = 0 if ascend_fia or native_split_fuse else 1
            if any(isinstance(value, bool) or not isinstance(value, int)
                   or value < minimum for value in lengths):
                raise ValueError(
                    f"{owner} {name} must contain positive integers")
            if max(lengths) != shape[maximum_field]:
                raise ValueError(
                    f"{owner} {name} maximum {max(lengths)} disagrees with "
                    f"shape {maximum_field}={shape[maximum_field]}")
            normalized[name] = lengths
        if not (ascend_fia or native_split_fuse) and any(request_query > request_kv for request_query, request_kv in zip(
                normalized["model_input_q_lens"],
                normalized["model_input_kv_lens"])):
            raise ValueError(
                f"{owner} model-input request requires q_lens <= kv_lens")
        if native_split_fuse:
            count = len(normalized["q_lens"])
            q_lens, kv_lens = normalized["model_input_q_lens"], normalized["model_input_kv_lens"]
            fresh = normalized["ascend_fia_prefill_no_cache"]
            dummy = sum(q_lens) != count
            if (graph_runtime_mode != "FULL"
                    or fresh != (normalized["q_lens"] == normalized["kv_lens"])
                    or len(q_lens) != count + int(dummy)
                    or q_lens[:count] != normalized["q_lens"]
                    or kv_lens[:count] != normalized["kv_lens"]
                    or (dummy and kv_lens[-1] != (q_lens[-1] if fresh else 0))):
                raise ValueError("FULL FIA SplitFuse must preserve real requests and its independent source tail")
        if ascend_fia:
            count = len(normalized["q_lens"])
            q_lens, kv_lens = normalized["model_input_q_lens"], normalized["model_input_kv_lens"]
            dummy = sum(q_lens) != count
            fresh = normalized["q_lens"] == normalized["kv_lens"]
            if (graph_runtime_mode != "FULL" or normalized["ascend_fia_prefill_no_cache"] != fresh
                    or q_lens[:count] != normalized["q_lens"] or kv_lens[:count] != normalized["kv_lens"]
                    or len(q_lens) != count + int(dummy)
                    or (dummy and kv_lens[-1] != (q_lens[-1] if fresh else 0))):
                raise ValueError("Ascend FULL FIA must preserve real lengths and its independent source dummy tail")
        if sum(normalized["q_lens"]) > sum(
                normalized["model_input_q_lens"]):
            raise ValueError(
                f"{owner} logical attention rows exceed model-input rows")
        if graph_runtime_mode == "NONE" and (
                normalized["q_lens"] != normalized["model_input_q_lens"]
                or normalized["kv_lens"]
                != normalized["model_input_kv_lens"]):
            raise ValueError(
                f"{owner} eager execution cannot carry graph padding")
        return
    if ascend_fia or native_split_fuse:
        raise ValueError("Ascend FULL FIA requires complete logical and physical request lengths")
    for name, maximum_field in (
            ("q_lens", "q_len"), ("kv_lens", "kv_len")):
        raw_lengths = normalized[name]
        if not isinstance(raw_lengths, (list, tuple)):
            raise TypeError(f"{owner} {name} must be a list or tuple")
        lengths = tuple(raw_lengths)
        if len(lengths) != shape["batch"]:
            raise ValueError(
                f"{owner} {name} must contain one value per request: "
                f"expected={shape['batch']}, actual={len(lengths)}")
        if any(isinstance(value, bool) or not isinstance(value, int)
               for value in lengths):
            raise TypeError(f"{owner} {name} must contain integers")
        empty_context = (name == "kv_lens" and (sparse_fa3 or (
            "mathematical_program" in normalized
            and normalized["mathematical_program"] == "bf16_mla_context_empty_rows_softmax_v1")))
        if any(value < 0 if empty_context else value <= 0 for value in lengths):
            raise ValueError(f"{owner} {name} must contain positive values")
        expected_maximum = shape[maximum_field]
        if max(lengths) != expected_maximum:
            raise ValueError(
                f"{owner} {name} maximum {max(lengths)} disagrees with "
                f"shape {maximum_field}={expected_maximum}")
        normalized[name] = lengths
    mathematical_cross_attention = ("mathematical_program" in normalized
        and normalized["mathematical_program"] in ("bf16_mla_context_softmax_v1", "bf16_mla_context_empty_rows_softmax_v1")
        and normalized["causal"] is False)
    mathematical_empty_causal = ("mathematical_program" in normalized
        and normalized["mathematical_program"] == "bf16_mla_causal_empty_rows_softmax_v1"
        and normalized["causal"] is True)
    native_mla_cross_attention = (owner == "FLASH_ATTN" and normalized["causal"] is False
        and (mla_context_combine or (
            "qk_head_dim" in shape and "v_head_dim" in shape
            and (shape["qk_head_dim"], shape["v_head_dim"]) == (192, 128))))
    if not (sparse_fa3 or mathematical_cross_attention or mathematical_empty_causal or native_mla_cross_attention) and any(request_query > request_kv for request_query, request_kv in zip(
            normalized["q_lens"], normalized["kv_lens"])):
        raise ValueError(
            f"{owner} each request requires q_lens <= kv_lens: "
            f"q_lens={normalized['q_lens']}, "
            f"kv_lens={normalized['kv_lens']}")


def _normalize_request_length_tuple(
    name: str,
    raw_lengths: Any,
    *,
    allow_zero: bool,
) -> tuple[int, ...]:
    if not isinstance(raw_lengths, (list, tuple)):
        raise TypeError(f"KV_CACHE {name} must be a list or tuple")
    lengths = tuple(raw_lengths)
    if not lengths:
        raise ValueError(f"KV_CACHE {name} cannot be empty")
    if any(isinstance(value, bool) or not isinstance(value, int)
           for value in lengths):
        raise TypeError(f"KV_CACHE {name} must contain integers")
    minimum = 0 if allow_zero else 1
    if any(value < minimum for value in lengths):
        raise ValueError(
            f"KV_CACHE {name} must contain values >= {minimum}")
    return lengths


# Public cache-scoped mathematical projections for these bound SM90 programs.
V4_VECTOR_ROOFLINE_LAUNCHES = {
    "dsv4_q_kv_rmsnorm": ("vllm_fused_q_kv_rmsnorm_triton",),
    "dsv4_inv_rope_fp8_quant": ("dsv41_fused_inv_rope_bf16",),
    "dsv4_indexer_q_rope_quant": (
        "vllm_0_30_sm90_v4_indexer_q_fp8_cutedsl_coarsen1",
        "vllm_0_30_sm90_v4_indexer_q_fp8_cutedsl_coarsen4", "vllm_0_30_sm90_v4_indexer_q_fp8_triton"),
    "dsv4_moe_route": ("vllm_dsv4_top6_triton_source_projection",),
    "dsv4_short_context_topk": ("vllm_dsv4_short_context_topk_triton",),
    "dsv41_save_compress_norm": ("vllm_0_30_sm90_v41_fused_save_compress_norm",),
}


_KDA_CHUNK_VARIANTS = ("kimi_k3_kda_prefill", "kimi_k3_kda_mixed", "kimi_k3_kda_context_prefill")


_KDA_CHUNK_SOURCE_FIELDS = {
    "source_component", "source_stage", "model_execution_version", "source_compiler",
    "source_input_layout", "source_norm_backend", "source_metadata_state",
    "source_initial_state_dtype", "source_output_final_state", "source_out",
    "source_use_qk_l2norm_in_kernel", "tensor_iterator_source", "metadata_dtype",
    "chunk_offsets_dtype", "source_use_gather", "source_selected_configs",
    "source_chunk_indices", "source_chunk_offsets"}


def _is_kda_chunk_source(kind, variant, attributes):
    return (kind is KernelType.VECTOR and variant in _KDA_CHUNK_VARIANTS
        and "source_component" in attributes
        and attributes["source_component"] == "vllm_0_30_kimi_k3_triton_chunk")


def _normalize_kda_verification(attributes, shape):
    """A private, fully allocated slot row for every logical sequence."""
    depth, stride = attributes["spec_depth"], attributes["state_stride_bytes"]
    indices, slots = attributes["state_indices"], attributes["state_pool_slots"]
    starts, accepted = attributes["query_start_loc"], attributes["num_accepted_tokens"]
    dim, heads = shape["head_dim"], shape["heads"]
    if (attributes["stage"] == "output_copy"
            or "source_component" in attributes and attributes["source_component"] != "vllm_0_30_kimi_k3_spec_decode"):
        raise ValueError("K3 verification requires its direct-output source stages")
    if "graph_logical_tokens" in attributes and (attributes["graph_logical_tokens"] != shape["rows"]
            or attributes["graph_model_input_tokens"] != shape["rows"]
            or any(extent != shape[key] for key, extent in attributes["model_input_shape"].items())):
        raise ValueError("K3 verification requires unpadded rows and live state slots")
    if (type(depth) is not int or not 0 < depth < 2**31 - 1
            or type(stride) is not int or stride % 4 or stride < heads * dim * (4 * dim + 6 * (3 + depth))
            or type(slots) is not int or slots <= 1 or stride * slots >= 2**63):
        raise ValueError("K3 verification requires the complete SD history and FP32 state in each cache block")
    width = depth + 1
    if (not isinstance(indices, (tuple, list)) or not indices
            or any(not isinstance(row, (tuple, list)) or len(row) != width
                   or any(type(i) is not int or not 0 < i < min(slots, 2**31) for i in row) for row in indices)
            or len({i for row in indices for i in row}) != width * len(indices)):
        raise ValueError("K3 verification requires disjoint private INT32 state columns")
    if (not isinstance(starts, (tuple, list)) or len(starts) != len(indices) + 1
            or any(type(i) is not int for i in starts) or starts[0] != 0 or starts[-1] != shape["rows"]
            or not len(indices) < shape["rows"] < 2**31
            or any(not 1 <= b - a <= width for a, b in zip(starts, starts[1:]))):
        raise ValueError("K3 verification requires a complete query partition containing draft tokens")
    if (not isinstance(accepted, (tuple, list)) or len(accepted) != len(indices)
            or any(type(n) is not int or not 1 <= n <= width for n in accepted)):
        raise ValueError("K3 verification requires the previous accepted counts including the target token")
    attributes["state_indices"] = tuple(tuple(row) for row in indices)
    attributes["query_start_loc"] = tuple(starts)
    attributes["num_accepted_tokens"] = tuple(accepted)


def _validate_kda_chunk_source_launch(hardware_id, variant, shape, dtype, attributes, launch):
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function
    required = _KDA_CHUNK_SOURCE_FIELDS | {"stage", "query_start_loc", "gate_lower_bound"}
    if required - set(attributes):
        raise ValueError("KDA chunk child requires complete source selection facts")
    if (attributes["stage"] != "chunk" or attributes["metadata_dtype"] != "int32"
            or attributes["chunk_offsets_dtype"] != "int64"
            or attributes["source_use_qk_l2norm_in_kernel"] is not True
            or attributes["source_output_final_state"] is not True
            or attributes["source_out"] != "original_v"
            or type(attributes["source_use_gather"]) is not bool):
        raise ValueError("KDA chunk child requires exact mixed dtype roles and complete source outputs")
    select = source_launch_function(hardware_id, "select_kda_chunk_stage_launch")
    expected = select(shape, dtype, variant, attributes, None)
    if launch != expected:
        device = hardware_id.removeprefix("nvidia_").upper()
        raise ValueError(f"KDA chunk child requires its exact {device} source launch and execution_variant")



def _validate_bound_bf16_sparse_tile_launches(launches, shape, attrs, variant):
    """Check the physical stages on the logical wrapper before kernel prediction."""
    if not launches:
        raise ValueError("BF16 sparse tile model requires explicitly bound source launches")
    rows = sum(attrs["q_lens"])
    heads = shape["num_query_heads"]
    packs = -(-heads // 64)
    roles = tuple(role for role, _ in launches)
    expected = []
    source = attrs["sparse_tile_model"] == "flashmla_sm90_bf16_source"
    kimi_remap = attrs["sparse_tile_model"] == "kimi_k31_single_tile_remap_bf16_core_reference"
    if kimi_remap:
        expected.append("index_remap")
    if source and attrs["source_index_remap_state"] not in ("build_current_indices", "provided_current_indices_and_counts"):
        raise ValueError("BF16 sparse source requires an explicit current index state")
    if source and attrs["source_index_remap_state"] == "provided_current_indices_and_counts":
        if (attrs["source_physical_indices_shape"] != (rows, attrs["topk_capacity"])
                or attrs["source_valid_counts_shape"] != (rows,)
                or attrs["source_index_producer_state"] != "same_current_logical_indices_ready"):
            raise ValueError("BF16 sparse index reuse requires current matching buffers")
    if source and attrs["source_index_remap_state"] == "build_current_indices":
        expected.append("index_sentinel_fill")
        if attrs["topk_capacity"] & (attrs["topk_capacity"] - 1):
            expected.append("valid_count_zero")
        expected.append("index_remap")
    if attrs["source_q_input_layout"] == "contiguous_unpadded" and heads != packs * 64:
        expected.append("q_padding_copy")
    if roles != (*expected, "attention_main"):
        raise ValueError("BF16 sparse source launches disagree with its index state or query backing")
    for role, launch in launches:
        if role == "q_padding_copy" and rows == 1:
            if launch != PhysicalTransferConfig("stream_copy", heads * 576 * 2, "d2d", "dram"):
                raise ValueError("BF16 sparse query copy requires its exact source D2D descriptor")
        elif not isinstance(launch, LaunchConfig):
            raise ValueError("BF16 sparse GPU stages require a bound kernel launch")
        elif role == "attention_main":
            algorithm = ("sm90_bf16_d576_implicit_causal_window_reference"
                if attrs["sparse_tile_model"] == "sm90_bf16_causal_window_reference"
                else "flashmla_vllm_0_30_sm90_v32_sparse_prefill_bf16_d576_topk_length")
            if kimi_remap:
                algorithm = "kimi_k31_flashmla_sm90_bf16_phase1_d576_topk_length"
            if (launch.algorithm != algorithm
                    or launch.grid != (rows * packs, 1, 1) or launch.block != (384, 1, 1)
                    or launch.cluster != (1, 1, 1) or launch.tiling is None
                    or dict(launch.tiling.tile_shape) != {"heads": 64, "selected_kv": 64, "qk_head_dim": 576, "value_head_dim": 512}):
                raise ValueError("BF16 sparse main launch disagrees with the bound SM90 source")
        elif role == "q_padding_copy" and launch.algorithm != "pytorch_2_13_sm90_strided_copy_bf16":
            raise ValueError("multirow BF16 sparse query padding requires the strided copy launch")
        elif role in ("index_sentinel_fill", "valid_count_zero") and launch.algorithm != "pytorch_2_13_sm90_fill_int32":
            raise ValueError("BF16 sparse index setup requires an int32 fill launch")
        elif role == "index_remap" and kimi_remap:
            if (launch.algorithm != "kimi_k31_sparse_index_remap_count_and_pad" or attrs["topk_capacity"] != 2048
                    or launch.grid != (rows, 1, 1) or launch.block != (256, 1, 1)
                    or dict(launch.parameters) != {"source_index_group_side_stream": float(variant == "dsa_sparse_decode")}):
                raise ValueError("Kimi K3.1 requires one eight-warp compaction CTA per 2048-index row")
        elif role == "index_remap" and launch.algorithm not in ("vllm_0_30_sm90_sparse_index_remap_count_compact",
                "vllm_0_30_sm90_sparse_index_remap_count_compact_tiled"):
            raise ValueError("BF16 sparse index remap stage requires a bound compaction launch")


def is_native_v4_cache_launch(variant, shape, launch):
    """SM90 V4 compressor or packed 584-byte, Q-normalizing SWA source."""
    if launch is None:
        return False
    if variant == "dsv4_compressed_state_cache":
        return launch.algorithm in ("vllm_dsv4_c4_norm_rope_store_cutedsl",
            "vllm_dsv4_c4_indexer_norm_rope_store_triton", "vllm_dsv4_c128_compress_block8_cutedsl",
            "vllm_dsv4_c128_norm_rope_store_cutedsl")
    return ((variant == "dsv4_compressor_state_cache" and launch.algorithm == "vllm_0_30_sm90_v4_save_partial_states")
            or (variant == "dsv4_qnorm_rope_kv_insert" and shape["cache_token_bytes"] == 584
                and launch.algorithm == "dsv4_fused_qnorm_rope_kv_insert"))


def v41_prefill_chunks(queries, lengths, ratio, max_model_len):
    """vLLM 0.30 IndexerMetadataBuilder, CP1, default 512 MiB FP32 logits.

    Each tuple is (first query, exclusive end, packed keys, skip gather).
    Only a single oversize request splits on the query axis. Its entire
    compressed context stays in the gather arena for all its query slices.
    """
    if (type(max_model_len) is not int or not 0 < max_model_len or ratio not in (1, 2)
            or not queries or len(queries) != len(lengths)
            or any(type(q) is not int or type(kv) is not int or not 0 < q <= kv <= max_model_len
                for q, kv in zip(queries, lengths, strict=True))):
        raise ValueError("V4.1 prefill requires complete C1/C2 rows within the configured context")
    logits = 512 * 1024**2 // 4
    arena = max_model_len * 40 // ratio
    groups = []
    start = cursor = 0
    while start < len(queries):
        stop, rows, width = start, 0, 0
        while stop < len(queries):
            m, n = rows + queries[stop], width + lengths[stop] // ratio
            if n > arena or m * n > logits:
                break
            rows, width = m, n
            stop += 1
        if stop == start:
            rows, width = queries[start], lengths[start] // ratio
            stop += 1
        if width > min(arena, logits):
            raise ValueError("V4.1 prefill cannot fit one score row and its full key context")
        limit = logits // width if width else rows
        for offset in range(0, rows, limit):
            groups.append((cursor + offset, cursor + min(offset + limit, rows), width, offset > 0))
        cursor += rows
        start = stop
    return tuple(groups)


def v41_prefill_rows(queries, lengths, first, end):
    """Visible request lengths at the end of this score submission."""
    rows, contexts = [], []
    base = 0
    for q, kv in zip(queries, lengths, strict=True):
        lo, hi = max(0, first - base), min(q, end - base)
        if lo < hi:
            rows.append(hi - lo)
            contexts.append(kv - q + hi)
        base += q
        if base >= end:
            break
    return tuple(rows), tuple(contexts)


def v41_prefill_skip_gather(shape, attrs):
    """Check the physical pitch and derive gather reuse from the original batch."""
    ratio = shape["compress_ratio"]
    width = attrs["v41_logits_width"]
    if "v41_prefill_chunk" not in attrs:
        if width != sum(kv // ratio for kv in attrs["kv_lens"]) or width <= 0:
            raise ValueError("V4.1 prefill requires its nonempty packed score extent")
        return False
    source = attrs["v41_prefill_chunk"]
    if (type(source) is not tuple or len(source) != 4
            or type(source[0]) is not tuple or type(source[1]) is not tuple):
        raise ValueError("V4.1 prefill chunk requires immutable source rows, context limit and ordinal")
    queries, lengths, limit, index = source
    chunks = v41_prefill_chunks(queries, lengths, ratio, limit)
    if type(index) is not int or not 0 <= index < len(chunks):
        raise ValueError("V4.1 prefill chunk ordinal is outside the source batch")
    first, end, packed, skip = chunks[index]
    if (width != packed or width <= 0 or (attrs["q_lens"], attrs["kv_lens"])
            != v41_prefill_rows(queries, lengths, first, end)):
        raise ValueError("V4.1 prefill chunk disagrees with its query rows or packed score extent")
    return skip


def _normalize_compute_attributes(kind: KernelType, variant: str,
                                  attributes: Mapping[str, Any],
                                  shape: Mapping[str, int],
                                  compute_dtype: str, *, launch=None, hardware_id=None):
    normalized = dict(attributes)
    if variant == "projected_attention_path":
        from astermind.engine.compute.uni3sim.src.kernel.predictors.projected_attention import normalize_attributes
        return normalize_attributes(kind, attributes, shape, compute_dtype)
    optional = set()
    rank_local_experts = kind is KernelType.FUSED_MOE and "source_projection_scope" in normalized
    if rank_local_experts:
        if (normalized["source_projection_scope"] != "replicated_tokens_rank_local_experts"
                or variant != "kimi_k3_marlin_experts" and (variant != "routed_experts"
                    or "mathematical_program" not in normalized or normalized["mathematical_program"] not in (
                        "unquantized_bf16_swiglu_v1", "unquantized_bf16_grouped_swiglu_v1",
                        "kimi_ep_marlin_swiglu_v1", "block_fp8_replicated_ep_swiglu_v1",
                        "dsv4_mxfp4_w4a16_swiglu_v1"))
                or any(key in normalized for key in ("marlin_matrix_reference", "modular_marlin_source"))):
            raise ValueError("rank-local expert projection requires an explicit unbound mathematical program")
        optional.add("source_projection_scope")
    sparse_fa3 = (kind is KernelType.FLASH_ATTN
        and "source_program" in normalized
        and normalized["source_program"] == "vllm_0_30_fa3_sparse_mla")
    full_decode_fa3 = (kind is KernelType.FLASH_ATTN
        and "source_program" in normalized
        and normalized["source_program"] == "vllm_0_30_fa3_gqa_full_decode")
    graph_token_domain_fields = {
        "graph_logical_tokens", "graph_model_input_tokens",
        "graph_runtime_mode", "model_input_shape",
    }
    if (kind is KernelType.FLASH_ATTN
            and variant in (
                "mla_prefill", "mla_decode", "mla_absorbed_prefill", "kimi_k3_nope_context_attention")):
        # The two deployment CUDA-graph facts are part of the MLA contract:
        # vLLM's MLA metadata builders read them (FlashAttnMLA split bound).
        required = {
            "causal", "kv_layout", "kv_dist", "q_lens", "kv_lens",
            "full_cuda_graphs", "max_cudagraph_capture_size",
        }
        # A graph-replayed MLA decode declares its step token domain; the
        # padded requests (query 0, seq_len 0) carry no attention work.
        optional = {
            "graph_logical_tokens", "graph_model_input_tokens",
            "graph_runtime_mode", "attention_backend", "mathematical_program", "source_program",
        }
        if variant == "mla_decode":
            optional.add("roofline_memory_scope")
            if ("roofline_memory_scope" in normalized and normalized["roofline_memory_scope"] not in
                    ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs")):
                raise ValueError("invalid sparse MLA main Roofline memory scope")
        if "source_program" in normalized and (not sparse_fa3 or variant != "mla_decode"):
            raise ValueError("sparse FA3 source requires an absorbed-MLA decode")
        if "mathematical_program" in normalized:
            programs = {"mla_decode": ("bf16_mla_decode_softmax_v1", "bf16_mla_causal_empty_rows_softmax_v1"),
                "mla_absorbed_prefill": ("bf16_mla_absorbed_prefill_softmax_v1",),
                "mla_prefill": ("bf16_mla_prefill_softmax_v1", "bf16_mla_context_softmax_v1", "bf16_mla_context_empty_rows_softmax_v1", "bf16_mla_one_shot_prefill_softmax_v1")}
            if variant not in programs or normalized["mathematical_program"] not in programs[variant]:
                raise ValueError("unknown or incompatible MLA mathematical program")
            if normalized["mathematical_program"] == "bf16_mla_one_shot_prefill_softmax_v1":
                required |= {"prefix_cache_threshold", "max_kv_chunk_capacity"}
        if variant in ("mla_prefill", "mla_absorbed_prefill"):
            optional.add("return_softmax_lse")
            if variant == "mla_absorbed_prefill" and "mathematical_program" in normalized:
                optional.add("absorbed_query_source")
        elif variant == "kimi_k3_nope_context_attention":
            required.add("return_softmax_lse")
            optional.update({"output_target", "context_start"})
    elif kind is KernelType.FLASH_ATTN:
        required = {
            "causal", "kv_layout", "kv_dist", "fa_ksteps",
            "fa_eff_mfrac", "q_lens", "kv_lens",
        }
        optional = {
            "model_input_q_lens", "model_input_kv_lens",
            "graph_runtime_mode", "mathematical_program", "ascend_fia_prefill_no_cache", "source_program",
        }
        if variant in ("prefill", "decode") and compute_dtype == "bf16":
            optional.add("fa3_main_text_sha256")
            if "fa3_main_text_sha256" in normalized:
                digest = normalized["fa3_main_text_sha256"]
                if (not isinstance(digest, str) or len(digest) != 64
                        or any(c not in "0123456789abcdef" for c in digest)):
                    raise ValueError("FA3 compiled main requires a function text SHA256")
        if variant in ("combine", "split_combine"):
            optional.add("roofline_memory_scope")
            if ("roofline_memory_scope" in normalized and normalized["roofline_memory_scope"] not in
                    ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs")):
                raise ValueError("invalid FA3 combine Roofline memory scope")
        if variant == "combine":
            optional.add("return_softmax_lse")
        if full_decode_fa3:
            required |= {"model_input_q_lens", "model_input_kv_lens",
                "graph_runtime_mode", "graph_model_input_tokens"}
            if not required.issubset(normalized) or variant not in ("decode", "combine"):
                raise ValueError("FA3 FULL decode requires its complete decode or combine source fields")
        elif sparse_fa3:
            if variant != "combine":
                raise ValueError("sparse FA3 source requires its MLA decode or combine stage")
        elif "source_program" in normalized and (normalized["source_program"] != "ascend_0_18_full_fia_split_fuse"
                or variant not in ("prefill", "decode")
                or compute_dtype != "bf16" or "mathematical_program" in normalized):
            raise ValueError("native FIA source requires a compatible BF16 call without a mathematical program")
        if "mathematical_program" in normalized and (
                normalized["mathematical_program"] not in ("gqa_softmax_v1", "ascend_0_18_full_fia_softmax_v1")
                or variant not in ("prefill", "decode")):
            raise ValueError("unknown or incompatible FLASH_ATTN mathematical program")
        ascend_fia = ("mathematical_program" in normalized
            and normalized["mathematical_program"] == "ascend_0_18_full_fia_softmax_v1")
        native_split_fuse = ("source_program" in normalized
            and normalized["source_program"] == "ascend_0_18_full_fia_split_fuse")
        if ascend_fia or native_split_fuse:
            required.add("ascend_fia_prefill_no_cache")
            optional.remove("ascend_fia_prefill_no_cache")
            if "ascend_fia_prefill_no_cache" not in normalized or type(normalized["ascend_fia_prefill_no_cache"]) is not bool:
                raise ValueError("Ascend FULL FIA requires its explicit source prefill state")
        elif "ascend_fia_prefill_no_cache" in normalized:
            raise ValueError("Ascend FIA state requires its declared source program")
    elif (kind is KernelType.FUSED_MOE
          and variant == "routed_experts"):
        required = {
            "tokens_per_expert", "local_tokens_per_expert",
            "expert_parallel_size", "expert_rank", "owned_experts",
            "expert_weight_tile_rows", "routed_scaling_factor",
            "routed_weight_dtype", "weight_group_size",
        }
        optional |= {"modular_marlin_source", "marlin_matrix_reference", "swiglu_limit", "mathematical_program", "source_logical_intermediate", "source_marlin_padding_columns", "bf16_expert_model",
            "source_dispatched_input_dtype", "source_input_quantization", "fp8_block_size"}
        refined = ("source_input_quantization" in normalized
                   and normalized["source_input_quantization"] == REFINED_FP8_MOE_QUANT)
        if refined != ("fp8_block_size" in normalized):
            raise ValueError("only refined Triton experts require an explicit FP8 block size")
        if refined and (type(normalized["fp8_block_size"]) is not int or normalized["fp8_block_size"] >= 128
                or normalized["fp8_block_size"] != fp8_moe_block_size(shape["hidden"], shape["intermediate"])
                or normalized["expert_parallel_size"] != 1 or "graph_runtime_mode" in normalized):
            raise ValueError("refined Triton expert scales must match the local EP-off FP8 grid")
        if (("source_input_quantization" in normalized)
                != ("source_dispatched_input_dtype" in normalized)):
            raise ValueError("pre-dispatch expert input dtype and quantization must be declared together")
        if "source_input_quantization" in normalized and (
                normalized["source_input_quantization"] not in ("pre_dispatch_group128_fp32_scales", REFINED_FP8_MOE_QUANT)
                or normalized["source_dispatched_input_dtype"] != "fp8"
                or "mathematical_program" not in normalized
                or normalized["mathematical_program"] not in (
                    "block_fp8_swiglu_v1", "block_fp8_replicated_ep_swiglu_v1")):
            raise ValueError("pre-dispatch expert quantization requires block-FP8 experts")
        if "bf16_expert_model" in normalized and (
                normalized["bf16_expert_model"] != "triton_reference"
                or "mathematical_program" not in normalized
                or normalized["mathematical_program"] != "unquantized_bf16_grouped_swiglu_v1"
                or normalized["expert_parallel_size"] != 2 or normalized["routed_scaling_factor"] != 1.0):
            raise ValueError("folded BF16 expert reference requires the Qwen BF16 EP2 Triton program with unit scaling")
        if ("mathematical_program" in normalized
                and normalized["mathematical_program"] == "sglang_0_5_19_fp8_fused_shared_swiglu_v1"):
            required.add("fused_shared_experts")
        if "swiglu_limit" not in normalized:
            normalized["swiglu_limit"] = None
        limit = normalized["swiglu_limit"]
        if limit is not None and (isinstance(limit, bool)
                or not isinstance(limit, (int, float))
                or not math.isfinite(limit) or limit <= 0):
            raise ValueError("routed_experts swiglu_limit must be finite positive or None")
        if (limit is not None and "routed_weight_dtype" in normalized
                and normalized["routed_weight_dtype"] != "mxfp4"):
            raise ValueError("clamped routed_experts currently requires MXFP4 weights")
        if "source_logical_intermediate" in normalized:
            if "source_marlin_padding_columns" not in normalized:
                raise ValueError("Marlin logical intermediate requires its padding width")
            logical = normalized["source_logical_intermediate"]
            padding = normalized["source_marlin_padding_columns"]
            if (type(logical) is not int or type(padding) is not int or logical <= 0 or padding < 0
                    or logical % 32 or shape["intermediate"] % 128
                    or logical + padding != shape["intermediate"]):
                raise ValueError("Marlin source logical/padded intermediate geometry is inconsistent")
        elif "source_marlin_padding_columns" in normalized:
            raise ValueError("Marlin padding requires its logical intermediate width")
        if "mathematical_program" in normalized and required.issubset(normalized):
            program = normalized["mathematical_program"]
            if program == "unquantized_bf16_swiglu_v1":
                valid = (compute_dtype == "bf16" and normalized["routed_weight_dtype"] == "bf16"
                    and normalized["weight_group_size"] == 0 and normalized["expert_parallel_size"] == 1
                    and normalized["expert_weight_tile_rows"] is None and limit is None
                    and normalized["routed_scaling_factor"] == 1.0 and "graph_runtime_mode" not in normalized)
            elif program == "unquantized_bf16_grouped_swiglu_v1":
                routed = normalized["source_valid_tokens"] if "source_valid_tokens" in normalized else shape["tokens"]
                valid = (compute_dtype == "bf16" and normalized["routed_weight_dtype"] == "bf16"
                    and normalized["weight_group_size"] == 0
                    and normalized["expert_weight_tile_rows"] is None and limit is None
                    and ("graph_runtime_mode" not in normalized or (
                        normalized["expert_parallel_size"] == 2 and normalized["routed_scaling_factor"] == 1.0
                        and not rank_local_experts and graph_token_domain_fields.issubset(normalized)
                        and normalized["graph_runtime_mode"] == "FULL"
                        and normalized["graph_logical_tokens"] == routed
                        and normalized["graph_model_input_tokens"] == shape["tokens"]
                        and normalized["model_input_shape"] == {key: value for key, value in shape.items()
                                                               if key != "dtype_bytes"})))
            elif program == "unquantized_bf16_legacy_grouped_swiglu_v1":
                valid = (compute_dtype == "bf16" and normalized["routed_weight_dtype"] == "bf16"
                    and normalized["weight_group_size"] == 0 and normalized["expert_parallel_size"] == 2
                    and shape["experts"] % 2 == 0 and normalized["routed_scaling_factor"] == 1.0
                    and normalized["expert_weight_tile_rows"] is None and limit is None
                    and "graph_runtime_mode" not in normalized)
            elif program == "block_fp8_swiglu_v1":
                valid = (compute_dtype == "bf16" and normalized["routed_weight_dtype"] == "fp8"
                    and normalized["weight_group_size"] == 0 and normalized["expert_parallel_size"] == 1
                    and normalized["expert_weight_tile_rows"] is None and limit is None
                    and shape["hidden"] % 128 == 0 and (refined or shape["intermediate"] % 128 == 0)
                    and ("graph_runtime_mode" not in normalized or (
                        graph_token_domain_fields.issubset(normalized)
                        and normalized["graph_runtime_mode"] == "FULL"
                        and normalized["graph_logical_tokens"] == normalized["graph_model_input_tokens"] == shape["tokens"]
                        and shape["tokens"] in (1, 2)
                        and normalized["model_input_shape"] == {key: value for key, value in shape.items()
                                                               if key != "dtype_bytes"}
                        and (shape["experts"], shape["topk"], shape["hidden"], shape["intermediate"])
                            == (256, 8, 6144, 256))))
            elif program == "sglang_0_5_19_fp8_fused_shared_swiglu_v1":
                valid = (compute_dtype == "bf16" and normalized["routed_weight_dtype"] == "fp8"
                    and normalized["weight_group_size"] == 0 and normalized["expert_parallel_size"] == 1
                    and normalized["expert_weight_tile_rows"] is None and limit is None
                    and (shape["experts"], shape["topk"], shape["hidden"], shape["intermediate"]) == (256, 8, 7168, 256)
                    and type(normalized["fused_shared_experts"]) is int and normalized["fused_shared_experts"] == 1
                    and normalized["routed_scaling_factor"] == 1.0 and "graph_runtime_mode" not in normalized)
            elif program == "flashinfer_0_6_18_sm90_cutlass_block_fp8_ep":
                ep = normalized["expert_parallel_size"]
                valid = (compute_dtype == "bf16" and normalized["routed_weight_dtype"] == "fp8"
                    and normalized["weight_group_size"] == 0 and ep > 1
                    and flashinfer_fp8_partition_limitation(shape["experts"], ep) is None
                    and normalized["expert_weight_tile_rows"] is None and limit is None
                    and (shape["experts"], shape["topk"], shape["hidden"], shape["intermediate"]) == (256, 8, 6144, 2048)
                    and normalized["routed_scaling_factor"] == 2.5 and "graph_runtime_mode" not in normalized)
            elif program == "block_fp8_replicated_ep_swiglu_v1":
                width = shape["intermediate"]
                valid = (compute_dtype == "bf16" and normalized["routed_weight_dtype"] == "fp8"
                    and normalized["weight_group_size"] == 0
                    and normalized["expert_parallel_size"] > 1
                    and width % 128 == 0 and 2048 % width == 0
                    and normalized["expert_weight_tile_rows"] is None and limit is None
                    and (shape["experts"], shape["topk"]) == (256, 8)
                    # V3 scales after the expert sum. The grouped router is
                    # a separate call, outside this block128 matrix program.
                    and (shape["hidden"] == 6144 and normalized["routed_scaling_factor"] == 2.5
                        or shape["hidden"] == 7168 and normalized["routed_scaling_factor"] == 1.0)
                    and "graph_runtime_mode" not in normalized)
            elif program == "kimi_ep_marlin_swiglu_v1":
                ep = normalized["expert_parallel_size"]
                width = shape["intermediate"]
                partial_fields = {"routing_source_stage", "output_is_reduced"}
                if partial_fields.intersection(normalized):
                    optional.update(partial_fields)
                    if (not partial_fields.issubset(normalized) or normalized["routing_source_stage"] != "kimi_moe_route"
                            or normalized["output_is_reduced"] is not False):
                        raise ValueError("Kimi INT4 math requires a separate Kimi route and unreduced outputs")
                if "source_expert_tensor_parallel_size" in normalized:
                    optional.add("source_expert_tensor_parallel_size")
                    tp = normalized["source_expert_tensor_parallel_size"]
                    # With EP disabled, each TP lane owns every expert and
                    # produces a partial for the subsequent tensor reduction.
                    if (type(tp) is not int or tp <= 1 or tp * width != 2048 or type(ep) is not int or ep < 1
                            or ep == 1 and not partial_fields.issubset(normalized)
                            or rank_local_experts or "modular_marlin_source" in normalized
                            or "marlin_matrix_reference" in normalized):
                        raise ValueError("Kimi expert shards require the source TP degree, exact local width and partial outputs")
                valid = (compute_dtype == "bf16" and normalized["routed_weight_dtype"] == "int4"
                    and normalized["weight_group_size"] == 32 and type(ep) is int
                    and ep >= 1
                    and normalized["expert_weight_tile_rows"] is None and limit is None
                    and (shape["experts"], shape["topk"], shape["hidden"]) == (384, 8, 7168)
                    # Expert ownership changes the histogram, not the INT4
                    # group alignment of each disjoint intermediate shard.
                    and width % normalized["weight_group_size"] == 0 and 2048 % width == 0
                    and normalized["routed_scaling_factor"] == 1.0 and "graph_runtime_mode" not in normalized)
            elif program == "dsv4_mxfp4_w4a16_swiglu_v1":
                width = shape["intermediate"]
                geometry = (shape["experts"], shape["topk"], shape["hidden"])
                if "source_expert_tensor_parallel_size" in normalized:
                    # V4.1 Flash EP-off: every TP rank receives the same routed
                    # tokens and owns a group32-aligned slice of all experts.
                    optional.add("source_expert_tensor_parallel_size")
                    tp = normalized["source_expert_tensor_parallel_size"]
                    valid_shard = (geometry == (384, 6, 5120) and type(tp) is int
                        and tp in (2, 4, 8) and width * tp == 2304 and width % 32 == 0
                        and normalized["expert_parallel_size"] == 1 and not rank_local_experts
                        and "source_logical_intermediate" not in normalized
                        and "modular_marlin_source" not in normalized and "marlin_matrix_reference" not in normalized)
                elif rank_local_experts:
                    # The down-projection group32 starts on the source weight-group boundary.
                    checkpoint_widths = {(256, 6, 4096): 2048, (384, 6, 5120): 2304, (384, 6, 7168): 3072}
                    logical = normalized["source_logical_intermediate"] if "source_logical_intermediate" in normalized else width
                    valid_shard = geometry in checkpoint_widths and logical % 32 == 0 and checkpoint_widths[geometry] % logical == 0
                else:
                    valid_shard = normalized["expert_parallel_size"] == 1 and (*geometry, width) in (
                        (256, 6, 4096, 256), (384, 6, 5120, 576))
                valid = (valid_shard and compute_dtype == "bf16" and normalized["routed_weight_dtype"] == "mxfp4"
                    and normalized["weight_group_size"] == 32 and normalized["expert_weight_tile_rows"] is None
                    and limit == 10.0 and "graph_runtime_mode" not in normalized)
            else:
                valid = False
            if not valid:
                raise ValueError("mathematical experts require their exact unpadded source program")
    elif kind is KernelType.FUSED_MOE and variant == "kimi_k3_marlin_experts":
        optional.update(("marlin_matrix_reference", "modular_marlin_source"))
        required = {
            "tokens_per_expert", "local_tokens_per_expert", "expert_parallel_size",
            "expert_rank", "owned_experts", "expert_weight_tile_rows",
            "activation_beta", "activation_linear_beta", "routed_scaling_factor",
        }
        width = shape["intermediate"]
        # vLLM 0.30 KimiMoE pads to 256 columns per model TP rank before
        # FusedMoEParallelConfig flattens the EP-off group across DP and TP.
        # Without DP, model and expert tensor groups coincide.
        optional.update(("expert_tensor_parallel_size", "tensor_parallel_size"))
        tp = normalized["expert_tensor_parallel_size"] if "expert_tensor_parallel_size" in normalized else 1
        model_tp = normalized["tensor_parallel_size"] if "tensor_parallel_size" in normalized else tp
        if (type(tp) is not int or tp < 1 or 3072 % tp
                or type(model_tp) is not int or model_tp < 1 or tp % model_tp
                or "tensor_parallel_size" in normalized and "expert_tensor_parallel_size" not in normalized
                or tp > 1 and ("expert_parallel_size" not in normalized or normalized["expert_parallel_size"] != 1
                    or rank_local_experts or width % 64 or width * tp != max(3072, 256 * model_tp))):
            raise ValueError("K3 Marlin expert tensor shard does not match the group32 checkpoint storage")
        distributed = ("expert_parallel_size" in normalized and type(normalized["expert_parallel_size"]) is int
                       and normalized["expert_parallel_size"] > 1)
        if ((shape["experts"], shape["topk"], shape["hidden"]) != (896, 16, 3584)
                or tp == 1 and width != 3072 and not ((rank_local_experts or distributed) and width % 32 == 0 and 3072 % width == 0)):
            raise ValueError("K3 Marlin expert source contract requires exact checkpoint geometry and group32 shards")
        if distributed and ("marlin_matrix_reference" in normalized or "roofline_memory_scope" in normalized):
            raise ValueError("K3 EP cannot use EP-off matrix launches or cache-boundary accounting")
        if ("expert_weight_tile_rows" in normalized and normalized["expert_weight_tile_rows"] is not None):
            raise ValueError("K3 Marlin expert source has no assigned physical weight tile rows")
        for key, value in (("activation_beta", 4.0), ("activation_linear_beta", 25.0), ("routed_scaling_factor", 1.0)):
            if key in normalized and (type(normalized[key]) not in (int, float) or normalized[key] != value):
                raise ValueError("K3 Marlin expert source requires configured SiTU beta4/linear_beta25 and scale1")
    elif kind is KernelType.FUSED_MOE:
        required = {
            "tokens_per_expert",
            "local_tokens_per_expert",
            "expert_parallel_size",
            "expert_rank",
            "owned_experts",
            "expert_weight_tile_rows",
        }
        optional = {
            "routed_scaling_factor", "routed_weight_dtype",
            "weight_group_size",
            # SGLang shared-experts fusion: the shared expert runs inside the
            # routed kernel as expert E with every token routed to it.
            "fused_shared_experts",
        }
        if variant in ("w1", "w2") and "source_moe_implementation" in normalized:
            optional.add("source_moe_implementation")
            if normalized["source_moe_implementation"] != "fused_experts_impl":
                raise ValueError("filtered expert assignments require fused_experts_impl")
        if variant == "w1" and "shared_expert_quantizer_in_flight" in normalized:
            optional.add("shared_expert_quantizer_in_flight")
            if (normalized["shared_expert_quantizer_in_flight"] is not True
                    or (shape["tokens"], shape["experts"], shape["topk"], shape["hidden"],
                        shape["intermediate"]) != (2, 256, 8, 6144, 256)
                    or normalized["routed_weight_dtype"] != "fp8"):
                raise ValueError("shared expert contention requires the two-token FP8 W1 geometry")
        if variant in ("w1", "w2") and "roofline_memory_scope" in normalized:
            optional.add("roofline_memory_scope")
            if normalized["roofline_memory_scope"] not in (
                    "initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs"):
                raise ValueError("invalid grouped projection Roofline memory scope")
    elif kind is KernelType.UNFUSED_MOE:
        required = {"tokens_per_expert", "expert_weight_tile_rows"}
    elif kind is KernelType.GEMM and variant == "kimi_k3_nope_bmm":
        required = {"source_position"}
    elif (kind is KernelType.GEMM and variant == "batched_gemm"):
        required = {
            "batch_layout", "a_batch_stride_elements",
            "b_batch_stride_elements", "c_batch_stride_elements",
            "weight_dtype", "weight_group_size",
        }
        optional.update({"mathematical_program", "scale_dtype", "bmm_operand_views"})
        if "mathematical_program" in normalized:
            program = normalized["mathematical_program"]
            if program == "batched_fp8_quantized_input_fp32_scales_v1":
                valid = (compute_dtype == "bf16" and normalized["weight_dtype"] == "fp8"
                    and normalized["weight_group_size"] == 128 and shape["k"] % 128 == 0
                    and shape["n"] % 128 == 0)
            elif program == "mxfp8_group32_ue8m0_v1":
                if "prepared_input" in normalized:
                    optional.add("prepared_input")
                    if (normalized["prepared_input"] != "fp8_group128_fp32_scales" or shape["k"] % 128
                            or normalized["batch_layout"] != "einsum_bhr_hdr_bhd"):
                        raise ValueError("Grouped projection requires prepared group128 FP8 rows with FP32 scales")
                valid = (compute_dtype == "bf16" and normalized["weight_dtype"] == "fp8"
                    and normalized["weight_group_size"] == 32 and normalized["scale_dtype"] == "ue8m0"
                    and shape["k"] % 32 == 0 and shape["n"] % 32 == 0)
            else:
                valid = False
            if not valid:
                raise ValueError("mathematical grouped FP8 requires declared block scales and BF16 C")
    elif kind is KernelType.GEMM and variant == "moe_router":
        required = {
            "score_function", "topk_method", "expert_group_count",
            "topk_group_count", "normalize_topk_probability",
            "weight_dtype", "weight_group_size",
        }
    elif kind is KernelType.SPARSE_ATTN_INDEXER:
        if variant == "dsa_index_reuse":
            required = {
                "reuse_semantics", "topk_capacity", "topk_index_dtype",
            }
        elif variant in (
                "dsa_indexer_prefill", "dsa_indexer_decode",
                "dsa_indexer_mixed", "dsv4_indexer_prefill",
                "dsv4_indexer_decode"):
            required = {
                "causal", "score_accumulator_dtype", "score_function",
                "cache_layout", "cache_quantization", "q_lens", "kv_lens",
                "request_phases", "topk_capacity", "topk_index_dtype",
                "topk_sentinel",
            }
            if variant in ("dsv4_indexer_prefill", "dsv4_indexer_decode"):
                optional = {"context_parallel_size", "v41_indexer_stage", "v41_logits_width",
                            "v41_prefill_max_model_len", "v41_prefill_chunk"}
                if "candidate_mode" in normalized:
                    required.update(("candidate_mode", "candidate_width", "candidate_output_columns"))
                if "v41_logits_width" in normalized and (type(normalized["v41_logits_width"]) is not int
                        or normalized["v41_logits_width"] <= 0 or "v41_indexer_stage" not in normalized):
                    raise ValueError("V4.1 logits require their positive source extent")
                if "v41_indexer_stage" in normalized and (
                        normalized["v41_indexer_stage"] not in ("score_inputs_and_logits", "row_topk")
                        or normalized["context_parallel_size"] != 1 or shape["compress_ratio"] not in (1, 2)
                        or shape["num_query_heads"] != 32):
                    raise ValueError("V4.1 candidate stages require their prepared CP1 C1/C2 32-head indexer")
                if "context_parallel_size" not in normalized:
                    normalized["context_parallel_size"] = None
            else:
                optional = {"mathematical_program", "context_parallel_size", "skip_topk_buffer_clear",
                    "clean_logits", "indexer_topk_backend", "model_execution_version",
                    "source_block_size", "source_block_table_inner_stride", "source_candidate_blocks",
                    "source_context_lens_layout", "source_cost_model", "source_decode_layout",
                    "source_deepgemm_snapshot", "source_indexer_input_stage", "source_indices",
                    "source_input_layout", "source_kv_cache_layout", "source_max_model_len",
                    "source_num_sms", "source_q_scale", "source_schedule_metadata",
                    "source_schedule_shape", "source_tie_refinement_policy", "source_component",
                    "source_parallel_mode", "source_dense_mha_metadata_layer", "source_topk_clear_state",
                    "source_prefill_chunks", "source_chunk_policy", "source_topk_cluster_size", "source_topk_route", "source_sm_budget"}
                for name in ("mathematical_program", "context_parallel_size",
                        "skip_topk_buffer_clear", "source_cost_model"):
                    if name not in normalized:
                        normalized[name] = None
                if normalized["source_cost_model"] not in (None, "vllm_0_30_bounded_stage_roofline_v1"):
                    raise ValueError("unknown DSA source_cost_model")
                if "packed_decode_cycle_weight_bytes_min" in normalized:
                    byte_count = normalized["packed_decode_cycle_weight_bytes_min"]
                    if (variant != "dsa_indexer_decode" or type(byte_count) is not int or byte_count <= 0
                            or normalized["source_cost_model"] is None
                            or normalized["mathematical_program"] != "dsa_weighted_relu_topk_v1"
                            or any(q != 1 for q in normalized["q_lens"])):
                        raise ValueError("paged indexer weight stream requires an ordinary single-token decode and positive rank-local bytes")
                    optional.add("packed_decode_cycle_weight_bytes_min")
                if normalized["source_cost_model"] is not None:
                    required |= {"clean_logits", "indexer_topk_backend", "model_execution_version",
                        "source_block_size", "source_block_table_inner_stride", "source_candidate_blocks",
                        "source_context_lens_layout", "source_decode_layout", "source_deepgemm_snapshot",
                        "source_indexer_input_stage", "source_indices", "source_input_layout",
                        "source_kv_cache_layout", "source_max_model_len", "source_num_sms", "source_q_scale",
                        "source_schedule_metadata", "source_schedule_shape", "source_tie_refinement_policy",
                        "source_parallel_mode", "source_dense_mha_metadata_layer", "source_topk_clear_state",
                        "source_sm_budget"}
                    if variant in ("dsa_indexer_prefill", "dsa_indexer_mixed"):
                        required.add("source_chunk_policy")
                    if variant in ("dsa_indexer_decode", "dsa_indexer_mixed"):
                        if "source_topk_route" not in normalized:
                            raise ValueError(
                                "DSA decode TopK route requires its complete launch-bound fields")
                        required.add("source_topk_route")
                        route = normalized["source_topk_route"]
                        if not isinstance(route, dict) or set(route) != {
                                "route", "cluster", "vector_width", "block_threads",
                                "dynamic_shared_bytes", "algorithm"}:
                            raise ValueError(
                                "DSA decode TopK route requires its complete launch-bound fields")
                        if type(route["route"]) is not str:
                            raise ValueError("DSA decode TopK route name must be a string")
                        if route["block_threads"] != 1024:
                            raise ValueError("DSA decode TopK route block threads must equal its source constant 1024")
                        if not isinstance(route["algorithm"], str):
                            raise ValueError("DSA decode TopK route algorithm must be a string")
                        if route["route"] == "cooperative":
                            if (type(route["cluster"]) is not int
                                    or route["cluster"] not in (2, 4, 8)
                                    or route["vector_width"] is not None
                                    or route["dynamic_shared_bytes"] is not None
                                    or route["algorithm"] != (
                                        "vllm_0_30_sm90_dsa_cooperative_topk_cs"
                                        f"{route['cluster']}_k{normalized['topk_capacity']}")):
                                raise ValueError(
                                    "cooperative TopK route facts are inconsistent with its launch")
                        elif route["route"] == "filtered_persistent":
                            if (route["cluster"] is not None
                                    or type(route["vector_width"]) is not int
                                    or route["vector_width"] not in (1, 2, 4)
                                    or type(route["dynamic_shared_bytes"]) is not int
                                    or route["dynamic_shared_bytes"] != 131072
                                    or route["algorithm"] != (
                                        "vllm_0_30_sm90_dsa_filtered_topk_vec"
                                        f"{route['vector_width']}_k{normalized['topk_capacity']}")):
                                raise ValueError(
                                    "filtered persistent TopK route facts are inconsistent with its launch")
                        else:
                            raise ValueError("unknown DSA decode TopK route")
                        if ("source_topk_cluster_size" in normalized
                                and normalized["source_topk_cluster_size"] != route["cluster"]):
                            raise ValueError(
                                "source_topk_cluster_size disagrees with the launch-bound TopK route")
                if "mathematical_program" in normalized and normalized["mathematical_program"] == "dsa_weighted_relu_specdecode_v1":
                    required |= {"num_speculative_tokens", "decode_threshold"}
        else:
            raise AssertionError(
                f"unhandled SPARSE_ATTN_INDEXER variant: {variant!r}")
        if "source_indexer_inputs" in normalized:
            if variant == "dsa_index_reuse" or "v41_indexer_stage" in normalized:
                raise ValueError("caller-supplied indexer launches require the complete scorer")
            binding = normalized["source_indexer_inputs"]
            if (not isinstance(binding, Mapping) or set(binding) != {"shape", "attributes"}
                    or not all(isinstance(value, Mapping) for value in binding.values())):
                raise ValueError("indexer source binding requires shape and attributes")
            physical, fields = binding["shape"], binding["attributes"]
            queries, phases = normalized["q_lens"], normalized["request_phases"]
            decode_rows = sum(q for q, phase in zip(queries, phases, strict=True) if phase == "decode")
            v4 = variant.startswith("dsv4_")
            component = "vllm_0_30_deepseek_v4_indexer" if v4 else "vllm_0_30_sparse_attn_indexer"
            actual = {"rows": sum(queries), "num_heads": shape["num_query_heads"], "head_dim": shape["head_dim"],
                "topk": normalized["topk_capacity"], "num_decode_tokens": decode_rows,
                "num_prefill_tokens": sum(queries) - decode_rows}
            if v4:
                actual["compress_ratio"] = shape["compress_ratio"]
            if (fields["source_component"] != component or normalized["context_parallel_size"] != 1
                    or any(physical[name] != value for name, value in actual.items())):
                raise ValueError("indexer source binding disagrees with its logical rows or physical component")
            if decode_rows:
                decode_queries = tuple(q for q, phase in zip(queries, phases, strict=True) if phase == "decode")
                if (physical["batch"] != len(decode_queries)
                        or any(q != physical["next_n"] for q in decode_queries)):
                    raise ValueError("indexer source decode shape disagrees with its actual request lengths")
            # The stage schedule is consumed after lowering, possibly by several methods.
            # Caller changes to chunk records must never change an already prepared plan.
            fields = dict(fields)
            fields["source_prefill_chunks"] = tuple(_immutable_mapping(chunk) for chunk in fields["source_prefill_chunks"])
            if "source_schedule_shape" in fields:
                fields["source_schedule_shape"] = tuple(fields["source_schedule_shape"])
            normalized["source_indexer_inputs"] = _immutable_mapping({
                "shape": _immutable_mapping(physical), "attributes": _immutable_mapping(fields)})
            optional.add("source_indexer_inputs")
        if "roofline_memory_scope" in normalized:
            if (variant == "dsa_index_reuse" or normalized["roofline_memory_scope"] not in (
                    "initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs")):
                raise ValueError("invalid sparse indexer Roofline memory scope")
            optional.add("roofline_memory_scope")
    elif kind is KernelType.SPARSE_ATTN:
        required = {
            "causal", "indexer_type", "kv_layout", "kv_dist", "q_lens",
            "kv_lens", "selected_kv_lens", "topk_capacity",
            "topk_index_dtype",
        }
        if variant in ("dsa_sparse_decode", "dsa_sparse_prefill", "dsa_sparse_mixed"):
            optional |= {"mla_cache_dtype", "sparse_tile_model"}
            if "packed_sparse_program" in normalized:
                required |= {"packed_sparse_program", "packed_schedule_build", "packed_sparse_remap", "mla_cache_dtype"}
                packed = normalized["packed_sparse_program"]
                optional.add("packed_local_query_heads")
                local_heads = glm_packed_local_heads(shape, variant, normalized)
                if "glm_flashmla_launch_observation" in normalized:
                    optional.add("glm_flashmla_launch_observation")
                    if (normalized["glm_flashmla_launch_observation"] is not True
                            or packed != "sm90_fp8_native_decode" or tuple(normalized["q_lens"]) != (1,) * 4
                            or shape["num_query_heads"] != 32 or normalized["topk_capacity"] != 2048):
                        raise ValueError("observed GLM FlashMLA requires four native q1 rows, 32 heads and topk 2048")

                remap = normalized["packed_sparse_remap"]
                stages = {"dsa_sparse_decode": "sm90_fp8_native_decode", "dsa_sparse_prefill": "sm90_fp8_bf16_prefill"}
                if (packed != "sm90_fp8_flattened" and (
                        shape["num_query_heads"] not in (32, 64) or variant not in stages or packed != stages[variant])
                        or compute_dtype != "bf16"
                        or (shape["qk_head_dim"], shape["v_head_dim"]) != (576, 512)
                        or normalized["mla_cache_dtype"] != "fp8_ds_mla" or normalized["topk_capacity"] % 128
                        or "sparse_tile_model" in normalized or type(normalized["packed_schedule_build"]) is not bool
                        or remap != "vllm_index_remap" and (
                            not glm_packed_remap_supported(packed, local_heads)
                            or remap not in (
                                "vllm_index_remap_caller", "vllm_index_group_build", "vllm_index_group_reuse"))):
                    raise ValueError("invalid packed GLM sparse FlashMLA source")
                if "packed_decode_cycle_weight_bytes_min" in normalized:
                    size = normalized["packed_decode_cycle_weight_bytes_min"]
                    if variant != "dsa_sparse_decode" or type(size) is not int or size <= 0:
                        raise ValueError("packed decode weight stream requires a positive rank-local byte count")
                    optional.add("packed_decode_cycle_weight_bytes_min")

                if remap in ("vllm_index_group_build", "vllm_index_group_reuse") and (
                        packed == "sm90_fp8_bf16_prefill" or len(set(normalized["q_lens"])) != 1
                        or shape["q_len"] > glm_sm90_decode_threshold(local_heads)
                        or (remap == "vllm_index_group_reuse" and normalized["indexer_type"] != "shared")):
                    raise ValueError("packed GLM index-group remap requires a uniform decode extent and its producer")
            if "roofline_memory_scope" in normalized:
                optional.add("roofline_memory_scope")
                if normalized["roofline_memory_scope"] not in ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs"):
                    raise ValueError("unknown sparse attention Roofline memory scope")
            if "sparse_tile_model" in normalized:
                tile_model = normalized["sparse_tile_model"]
                if (tile_model not in ("flashmla_sm90_bf16_source", "flashmla_sm90_bf16_reference",
                        "sm90_bf16_causal_window_reference", "kimi_k31_single_tile_remap_bf16_core_reference")
                        or compute_dtype != "bf16" or "mla_cache_dtype" in normalized
                        or (shape["qk_head_dim"], shape["v_head_dim"]) != (576, 512)):
                    raise ValueError("sparse tiled attention requires an explicit BF16 FlashMLA source or reference")
                source_bound = "source_cost_model" in normalized and normalized["source_cost_model"] is not None
                if source_bound != (tile_model == "flashmla_sm90_bf16_source"):
                    raise ValueError("sparse tile model and backend source fields disagree")
                if not source_bound:
                    required |= {"source_q_input_layout", "source_q_backing_heads"}
                    layouts = {"contiguous_unpadded": shape["num_query_heads"]}
                    if tile_model == "sm90_bf16_causal_window_reference":
                        required.add("loop_window_tokens")
                        if ("loop_window_tokens" not in normalized or type(normalized["loop_window_tokens"]) is not int
                                or normalized["loop_window_tokens"] != normalized["topk_capacity"] or normalized["causal"] is not True):
                            raise ValueError("BF16 sparse window reference requires its actual causal window capacity")
                    if tile_model in ("sm90_bf16_causal_window_reference", "kimi_k31_single_tile_remap_bf16_core_reference"):
                        layouts["caller_padded_head_backing"] = -(-shape["num_query_heads"] // 64) * 64
                    if ("source_q_input_layout" not in normalized or normalized["source_q_input_layout"] not in layouts
                            or "source_q_backing_heads" not in normalized
                            or normalized["source_q_backing_heads"] != layouts[normalized["source_q_input_layout"]]):
                        raise ValueError("BF16 sparse reference query backing disagrees with its layout")
            if "mla_cache_dtype" in normalized and normalized["mla_cache_dtype"] != "fp8_ds_mla":
                raise ValueError("explicit sparse cache dtype must be fp8_ds_mla")
            optional |= {"model_execution_version", "source_attention_backend", "source_block_size",
                "source_block_stride_rows", "source_component", "source_cost_model",
                "source_extra_cache", "source_flashmla_snapshot", "source_hisparse",
                "source_index_inputs_layout", "source_index_remap_state", "source_index_remap_stream",
                "source_kv_cache_layout", "source_metadata_layout", "source_parallel_mode",
                "source_q_backing_heads", "source_q_input_layout", "source_attn_sink",
                "tensor_iterator_source"}
            reuse_facts = {"source_physical_indices_shape", "source_valid_counts_shape", "source_index_producer_state"}
            tiled_reuse = ("sparse_tile_model" in normalized and "source_index_remap_state" in normalized
                and normalized["source_index_remap_state"] == "provided_current_indices_and_counts")
            if tiled_reuse or normalized.keys() & reuse_facts:
                if ("source_index_remap_state" not in normalized or normalized["source_index_remap_state"]
                        != "provided_current_indices_and_counts" or not reuse_facts <= normalized.keys()):
                    raise ValueError("BF16 sparse physical index reuse requires complete current producer facts")
                optional |= reuse_facts
            if "source_cost_model" not in normalized:
                normalized["source_cost_model"] = None
            if normalized["source_cost_model"] not in (None, "vllm_0_30_bounded_stage_roofline_v1"):
                raise ValueError("unknown DSA sparse source_cost_model")
            if normalized["source_cost_model"] is not None:
                required |= {"model_execution_version", "source_attention_backend", "source_block_size",
                    "source_block_stride_rows", "source_component", "source_extra_cache",
                    "source_flashmla_snapshot", "source_hisparse", "source_index_inputs_layout",
                    "source_index_remap_state", "source_index_remap_stream", "source_kv_cache_layout",
                    "source_metadata_layout", "source_parallel_mode", "source_q_backing_heads",
                    "source_q_input_layout", "source_attn_sink", "tensor_iterator_source"}
                if "sparse_tile_model" in normalized:
                    optional.add("source_tie_refinement_policy")
                else:
                    required.add("source_tie_refinement_policy")
        if variant in ("dsa_sparse_prefill", "dsa_sparse_mixed"):
            optional.add("mathematical_program")
            if "mathematical_program" in normalized and (
                    normalized["mathematical_program"] != "bf16_latent_force_mqa_v1"
                    or compute_dtype != "bf16" or shape["qk_head_dim"] != 576 or shape["v_head_dim"] != 512):
                raise ValueError("DSA prefill math requires its BF16 latent force-MQA program")
        if variant == "dsa_sparse_decode" and "mathematical_program" in normalized:
            program = normalized["mathematical_program"]
            required.add("mathematical_program")
            if program == "bf16_latent_specdecode_v1":
                required |= {"num_speculative_tokens", "decode_threshold"}
            elif program == "bf16_latent_reused_topk_v1":
                required.add("reused_selection_kv_lens")
            else:
                raise ValueError("unknown DSA decode mathematical program")
            if compute_dtype != "bf16" or shape["qk_head_dim"] != 576 or shape["v_head_dim"] != 512:
                raise ValueError("DSA decode math requires BF16 latent576/512 source geometry")
        if variant in ("dsv4_sparse_prefill", "dsv4_sparse_decode"):
            # DeepSeek-V4 attends the SWA window from the full-resolution
            # cache alongside the selected compressed states, so the window
            # lengths are part of the contract.
            required |= {"swa_kv_lens"}
            optional |= {"compressed_selection", "compressed_tier", "mathematical_program", "source_flashmla_schedule", "live_query_heads",
                         "source_component"}
            if "live_query_heads" in normalized:
                heads = normalized["live_query_heads"]
                if type(heads) is not int or not 1 <= heads <= 128 or -(-heads // 64) * 64 != shape["num_query_heads"]:
                    raise ValueError("V4 live query heads require their matching padded 64-head packs")
            if "source_prefill_index_workspace" in normalized:
                if (variant != "dsv4_sparse_prefill" or normalized["source_prefill_index_workspace"] is not True
                        or "compressed_tier" not in normalized or shape["compress_ratio"] not in (1, 2)
                        or not normalized["compressed_tier"] and (shape["compress_ratio"] != 1
                            or "live_query_heads" not in normalized or "mathematical_program" not in normalized
                            or normalized["mathematical_program"] != "dsv4_sparse_softmax_flops_bytes_v1")):
                    raise ValueError("V4.1 index workspace requires its sparse prefill caller")
                optional.add("source_prefill_index_workspace")
            if "source_flashmla_schedule" in normalized:
                if variant.endswith("prefill"):
                    required.add("source_flashmla_chunk_sizes")
                    chunks = tuple(normalized["source_flashmla_chunk_sizes"])
                    if any(type(size) is not int or size <= 0 for size in chunks) or sum(chunks) != shape["batch"]:
                        raise ValueError("FlashMLA prefill chunks must cover every request in order")
                    normalized["source_flashmla_chunk_sizes"] = chunks
                allowed = ("bf16_sparse_prefill",) if variant.endswith("prefill") else ("build_current_context", "provided_current_context")
                if (normalized["source_flashmla_schedule"] not in allowed or shape["compressed_state_bytes"] != 584
                        or shape["swa_token_bytes"] != 584 or shape["qk_head_dim"] != 512 or shape["v_head_dim"] != 512
                        or shape["num_query_heads"] not in (64, 128) or compute_dtype != "bf16"
                        or variant.endswith("decode") and any(q != 1 for q in normalized["q_lens"])):
                    raise ValueError("FlashMLA SM90 V4 requires its 584-byte cache and explicit current schedule")
            if "compressed_tier" in normalized and type(normalized["compressed_tier"]) is not bool:
                raise TypeError("DSV4 compressed_tier must be boolean")
            if "mathematical_program" in normalized:
                program = normalized["mathematical_program"]
                if program not in ("dsv4_sparse_softmax_flops_bytes_v1", "vllm_0_30_dspark_swa_noncausal_softmax_v1"):
                    raise ValueError("unknown V4 sparse mathematical program")
                if program == "vllm_0_30_dspark_swa_noncausal_softmax_v1":
                    required.add("num_speculative_tokens")
                    if (variant != "dsv4_sparse_decode" or compute_dtype != "bf16"
                            or shape["compress_ratio"] != 1 or shape["window_size"] != 128
                            or shape["num_query_heads"] not in (64, 128)
                            or shape["qk_head_dim"] != 512 or shape["v_head_dim"] != 512):
                        raise ValueError("DSpark sparse math requires BF16 512/512 SWA128 uncompressed decode")
            if launch is not None and launch.algorithm in (
                    "flashmla_dsv4_sparse_prefill", "flashmla_dsv4_splitkv_sparse_decode"):
                required.add("source_component")
                if normalized.get("source_component") != "vllm_0_30_symbolic_v4_sparse":
                    raise ValueError(
                        "V4 sparse physical launch requires its exact symbolic source identity")
            if "compressed_selection" not in normalized:
                normalized["compressed_selection"] = "candidate_upper_bound"
        if variant == "dsv4_sparse_decode":
            # The split-KV decode writes one FP32 partial (value + LSE
            # scratch) per (request, split) for the combine kernel; the
            # per-request split count is a discrete FlashMLA tile-scheduler
            # launch fact (flash_mla_sched_meta.num_splits), so it is part
            # of the contract rather than a predictor estimate.
            if "mathematical_program" in normalized:
                optional.add("split_counts")
                if "split_counts" not in normalized:
                    normalized["split_counts"] = None
            else:
                required |= {"split_counts"}
    elif kind is KernelType.KV_CACHE:
        if variant == "paged_kv_cache":
            required = {
                "cache_layout", "cache_head_layout", "kv_cache_dtype",
                "cache_storage_matches_input", "slot_mapping_all_valid",
                "vector_copy_base_alignment_bytes",
            }
            optional.update(("distinct_cache_slots", "model_execution_version", "source_input_layout", "valid_token_count"))
            live = shape["seq_len"]
            if "valid_token_count" in normalized:
                live = normalized["valid_token_count"]
                if (type(live) is not int or not 0 <= live < shape["seq_len"]
                        or normalized["slot_mapping_all_valid"] is not False):
                    raise ValueError("paged KV requires a shorter valid prefix followed by PAD slots")
            if "distinct_cache_slots" in normalized:
                count = normalized["distinct_cache_slots"]
                if type(count) is not int or not 0 <= count <= live or (count == 0 and live > 0):
                    raise ValueError("distinct_cache_slots must be zero only for an empty prefix and cannot exceed valid rows")
        elif variant == "mla_kv_cache":
            required = {"cache_layout", "cache_write_semantics"}
            optional = {"mla_append_source", "source_dummy_run", "cache_write_valid_rows"}
            packed_fields = {"cache_token_bytes", "scale_bytes_per_token"}
            if compute_dtype == "uint8":
                required |= {"quantization", "mathematical_program"}
                if (not packed_fields.issubset(shape) or shape["compressed_dim"] != 576
                        or shape["cache_token_bytes"] != 656 or shape["scale_bytes_per_token"] != 16
                        or "quantization" not in normalized or normalized["quantization"] != "fp8_ds_mla"
                        or "mathematical_program" not in normalized
                        or normalized["mathematical_program"] != "vllm_0_30_fp8_ds_mla_append_v1"):
                    raise ValueError("packed MLA append requires 512 FP8 values, four FP32 scales and BF16 RoPE64")
            elif packed_fields.intersection(shape):
                raise ValueError("packed MLA fields require a packed cache")
            elif "mathematical_program" in normalized:
                optional.add("mathematical_program")
                if (normalized["mathematical_program"] != "bf16_mla_cache_append_v1"
                        or compute_dtype != "bf16" or shape["compressed_dim"] != 576
                        or "quantization" in normalized or "mla_append_source" in normalized):
                    raise ValueError("BF16 MLA append math requires unquantized 512+64 rows without a native source")
                if "source_projection_scope" in normalized:
                    optional.add("source_projection_scope")
                    if normalized["source_projection_scope"] != "specification_roofline":
                        raise ValueError("BF16 MLA append projection requires explicit specification Roofline scope")
            if ("mla_append_source" in normalized and (
                    normalized["mla_append_source"] not in ("k31_bf16_aligned_512_64_valid_slots", "vllm_bf16_aligned_512_64_valid_slots")
                    or compute_dtype != "bf16" or shape["compressed_dim"] != 576)):
                raise ValueError("MLA append requires BF16 latent512/PE64 valid-slot source")
        elif variant == "dsa_fp8_index_cache":
            required = {
                "cache_layout", "cache_write_semantics", "quantization",
            }
            optional.update(("source_dummy_run", "cache_write_valid_rows"))
            if "fused_index_key_norm" in normalized:
                required |= {"fused_index_key_norm", "topk_capacity"}
                optional.add("source_projection_scope")
        elif variant == "dsv4_compressed_state_cache":
            required = {
                "cache_layout", "cache_write_semantics", "quantization",
                "state_old_lens", "state_new_lens",
            }
            optional = {"finish_stage", "mathematical_program", "source_component",
                        "source_dummy_run", "cache_write_valid_rows"}
            if shape["compress_ratio"] in (1, 2) and shape["state_bytes"] == 584:
                required.add("source_component")
                if ("source_component" in normalized
                        and normalized["source_component"] != "vllm_0_30_symbolic_v4_compressor"):
                    raise ValueError("V4.1 latent store requires its exact source identity")
            if shape["compress_ratio"] in (1, 2) and shape["state_bytes"] == 132:
                required.add("source_component")
                if ("source_component" in normalized
                        and normalized["source_component"] != "vllm_0_30_v41_index_k_store"):
                    raise ValueError("V4.1 index K store requires its exact source identity")
            if (launch is not None and shape["compress_ratio"] == 128
                    and shape["state_bytes"] == 584):
                required.add("source_component")
                if ("source_component" in normalized
                        and normalized["source_component"] != "vllm_0_30_symbolic_v4_compressor"):
                    raise ValueError("V4 C128 finish requires its exact source identity")
            if (launch is not None and shape["compress_ratio"] == 4
                    and shape["state_bytes"] in (132, 584)):
                required.add("source_component")
                if ("source_component" in normalized
                        and normalized["source_component"] != "vllm_0_30_symbolic_v4_compressor"):
                    raise ValueError("V4 C4 finish requires its exact source identity")
            if "finish_stage" not in normalized:
                normalized["finish_stage"] = None
        elif variant == "dsv4_qnorm_rope_kv_insert":
            required = {
                "cache_layout", "cache_write_semantics", "quantization",
                "slot_mapping_all_valid",
            }
            optional = {"mathematical_program", "apply_q_norm", "source_component",
                        "source_dummy_run", "cache_write_valid_rows"}
            if "source_component" in normalized and normalized["source_component"] not in (
                    "vllm_0_30_symbolic_v4_swa_insert", "vllm_0_30_v41_swa_insert"):
                raise ValueError("V4 SWA insert requires a recognized source identity")
            if launch is not None:
                if launch.algorithm == "dsv4_fused_qnorm_rope_kv_insert":
                    required.add("source_component")
                    if normalized.get("source_component") != "vllm_0_30_symbolic_v4_swa_insert":
                        raise ValueError(
                            "V4 QNorm/RoPE physical launch requires its exact source identity")
                elif launch.algorithm == "dsv41_fused_rope_kv_insert":
                    required.add("source_component")
                    if normalized.get("source_component") != "vllm_0_30_v41_swa_insert":
                        raise ValueError(
                            "V4.1 SWA physical launch requires its exact source identity")
            if "apply_q_norm" in normalized and normalized["apply_q_norm"] is not False:
                raise ValueError("V4.1 packed insert requires apply_q_norm=False")
            if "apply_q_norm" in normalized:
                unbound_projection = (
                    launch is None
                    and normalized.get("mathematical_program") == "v41_cache_update_v1")
                if not unbound_projection:
                    required.add("source_component")
                    if normalized.get("source_component") != "vllm_0_30_v41_swa_insert":
                        raise ValueError("V4.1 packed insert requires its exact source identity")
                elif ("source_component" in normalized
                      and normalized["source_component"] != "vllm_0_30_v41_swa_insert"):
                    raise ValueError("V4.1 packed insert requires its exact source identity")
                for name in ("distinct_rope_positions", "distinct_cache_slots"):
                    optional.add(name)
                    if name in normalized and (type(normalized[name]) is not int
                            or not 1 <= normalized[name] <= shape["seq_len"]):
                        raise ValueError(f"{name} must count at least one and at most all input rows")
            if "mathematical_program" in normalized:
                if normalized["mathematical_program"] == "vllm_0_30_dspark_partial_context_insert_v1":
                    required.add("valid_token_count")
                elif normalized["mathematical_program"] != "v41_cache_update_v1":
                    raise ValueError("unknown DSV4 cache-insert mathematical program")
        elif variant == "dsv4_compressor_state_cache":
            required = {
                "cache_layout", "cache_write_semantics",
            }
            optional = {"source_component", "source_dummy_run", "cache_write_valid_rows"}
            if launch is not None:
                required.add("source_component")
                if ("source_component" in normalized
                        and normalized["source_component"] != "vllm_0_30_symbolic_v4_compressor"):
                    raise ValueError("V4 partial-state save requires its exact source identity")
        else:
            raise AssertionError(
                f"unhandled KV cache update variant: {variant!r}")
    elif kind is KernelType.VECTOR and variant in (
            "elementwise", "elementwise_pytorch_vec4"):
        required = {"reads", "writes", "operation"}
        optional = {"helper_launch", "tensor_iterator_source", "copy_dispatch", "mathematical_program", "source_component",
            "source_dummy_run", "all_slot_mapping_PAD", "indices_fill", "used_lengths_fill",
            "effective_KV_rows", "cache_read_bytes", "output_value"}
        if variant == "elementwise":
            optional.add(CANN_ROTARY_MUL_HEAD_ATTRIBUTE)
            if ("source_component" in normalized
                    and normalized["source_component"] == "torch213_bf16_contiguous_aligned_sigmoid"):
                optional.add("source_projection_scope")
        if "engram_lookback_contexts" in normalized:
            required.update(("engram_lookback_contexts", "source_component"))
            contexts = _normalize_request_length_tuple("engram_lookback_contexts", normalized["engram_lookback_contexts"], allow_zero=True)
            if (compute_dtype != "int32" or "source_component" not in normalized
                    or normalized["source_component"] != "vllm_0_30_v41_engram_lookback"
                    or normalized["operation"] != "unary" or shape["element_count"] % 3
                    or shape["element_count"] < len(contexts) * 3):
                raise ValueError("Engram runner lookback needs one three-token row per reserved request slot")
            normalized["engram_lookback_contexts"] = contexts
        if "engram_mask_stage" in normalized:
            required.update(("engram_mask_stage", "source_component"))
            if (compute_dtype != "bool" or "source_component" not in normalized
                    or normalized["source_component"] != "pytorch_2_13_v41_engram_mask"
                    or normalized["operation"] != "unary"
                    or normalized["engram_mask_stage"] not in ("token_sentinel", "history_sentinel", "keep_tokens")):
                raise ValueError("unknown Engram runner mask")
        if "engram_query_lens" in normalized or "engram_context_lens" in normalized:
            required.update(("engram_query_lens", "engram_context_lens", "source_component"))
            q = _normalize_request_length_tuple("engram_query_lens", normalized["engram_query_lens"], allow_zero=False)
            c = _normalize_request_length_tuple("engram_context_lens", normalized["engram_context_lens"], allow_zero=True)
            if (compute_dtype != "int32" or normalized["source_component"] != "vllm_0_30_v41_ngram_hash"
                    or normalized["operation"] != "unary" or "mathematical_program" in normalized
                    or len(q) != len(c) or shape["element_count"] != 48 * sum(q)):
                raise ValueError("Engram stateless hash requires two tables and 24 INT32 columns/token")
            normalized["engram_query_lens"], normalized["engram_context_lens"] = q, c
        if "candidate_stage" in normalized:
            required.update(("candidate_stage", "candidate_mode", "candidate_width", "candidate_rows",
                "candidate_output_columns", "candidate_visible_scores", "candidate_visible_blocks",
                "candidate_marked_blocks", "candidate_has_starts"))
            if (compute_dtype != "fp32" or normalized["operation"] != "unary" or "mathematical_program" in normalized
                    or type(normalized["candidate_has_starts"]) is not bool
                    or any(type(normalized[key]) is not int or normalized[key] < 0 for key in (
                        "candidate_rows", "candidate_width", "candidate_output_columns", "candidate_visible_scores",
                        "candidate_visible_blocks", "candidate_marked_blocks"))
                    or shape["element_count"] != normalized["candidate_rows"] * normalized["candidate_width"]
                    or normalized["candidate_output_columns"] != 2048
                    or normalized["candidate_visible_scores"] > shape["element_count"]
                    or normalized["candidate_visible_blocks"] > normalized["candidate_rows"] * ((normalized["candidate_width"] + 7) // 8)):
                raise ValueError("candidate phases need consistent physical row/score extents")
            rows, live = normalized["candidate_rows"], normalized["candidate_visible_scores"]
            blocks, marked = normalized["candidate_visible_blocks"], normalized["candidate_marked_blocks"]
            if (not max(blocks, 8 * blocks - 7 * rows) <= live <= 8 * blocks
                    or not min(blocks, 2048) <= marked <= min(blocks, rows * 2048)
                    or normalized["candidate_width"] <= 8 * 2048 and marked != blocks):
                raise ValueError("candidate mask must retain valid blocks up to the per-row capacity")
        if "engram_width" in normalized or "engram_streams" in normalized:
            required.update(("engram_width", "engram_streams", "source_component"))
            if (normalized["source_component"] != "vllm_0_30_v41_engram_gate" or compute_dtype != "bf16"
                    or normalized["operation"] != "unary" or "mathematical_program" in normalized
                    or any(type(normalized[key]) is not int or normalized[key] < 1 for key in ("engram_width", "engram_streams"))
                    or shape["element_count"] % (normalized["engram_width"] * normalized["engram_streams"])):
                raise ValueError("Engram gate needs complete BF16 token/stream rows")
        if "pointwise_source_operation" in normalized:
            required.update(("pointwise_source_operation", "source_rows", "source_input_strides_bytes", "source_address_alignments"))
            rows = normalized["source_rows"]
            if (type(rows) is not int or rows < 1 or shape["element_count"] % rows
                    or compute_dtype != "bf16" or variant != "elementwise"
                    or "mathematical_program" in normalized or normalized["pointwise_source_operation"] not in ("add", "sub", "mul")
                    or normalized["operation"] != ("add" if normalized["pointwise_source_operation"] == "sub" else normalized["pointwise_source_operation"])):
                raise ValueError("row binary requires its typed BF16 iterator geometry and operation")
            normalized["source_input_strides_bytes"] = tuple(tuple(row) for row in normalized["source_input_strides_bytes"])
            normalized["source_address_alignments"] = tuple(normalized["source_address_alignments"])
        if ("mathematical_program" in normalized
                and normalized["mathematical_program"] not in (
                    "vllm_0_30_fa3_aot_tail_clear", "vllm_0_30_dspark_typed_role_bytes_v1",
                    "v41_engram_elementwise_v1", "v41_fpga_engram_unpack_v1")
                and not (
                    normalized["mathematical_program"] == "dense_bf16_source_flops_bytes_v1"
                    and compute_dtype == "bf16" and variant == "elementwise"
                    and "operation" in normalized
                    and normalized["operation"] in ("add", "mul", "unary", "copy", "fill", "read", "cast_bf16_float32"))
                and not (
                    normalized["mathematical_program"] == "dense_fp16_source_flops_bytes_v1"
                    and compute_dtype == "fp16" and variant == "elementwise"
                    and "operation" in normalized and normalized["operation"] == "fill"
                    and normalized["reads"] == 0 and normalized["writes"] == 1)):
            raise ValueError("elementwise source math requires its explicit BF16 or FP16 program")
        if ("mathematical_program" in normalized and normalized["mathematical_program"] == "vllm_0_30_dspark_typed_role_bytes_v1"
                and (variant != "elementwise" or compute_dtype not in ("bool", "int32", "int64", "fp32", "bf16")
                    or normalized["operation"] not in ("read", "fill"))):
            raise ValueError("DSpark typed payload requires explicit read/write-only roles in their original dtype")
        materialization_fields = {
            "input_materialization",
            "input_outer_groups",
            "input_rows_per_group",
            "input_group_stride_elements",
            "input_row_stride_elements",
        }
        present_materialization_fields = (
            materialization_fields & set(normalized))
        if present_materialization_fields:
            if ("operation" not in normalized
                    or normalized["operation"] != "copy"):
                raise ValueError(
                    "VECTOR grouped input materialization requires copy")
            required |= materialization_fields
    elif kind is KernelType.VECTOR and variant in ("dsv32_fused_norm_rope", "dsv32_fused_q"):
        required = {"has_indexer", "index_rope_interleave"}
        optional.add("roofline_memory_scope")
        if ("roofline_memory_scope" in normalized and normalized["roofline_memory_scope"] not in
                ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs")):
            raise ValueError("invalid V32 fusion Roofline memory scope")
        if variant == "dsv32_fused_norm_rope":
            required |= {"mla_cache_dtype", "cache_slot_scope"}
            optional.add("valid_cache_rows")
            if "cache_slot_scope" in normalized and normalized["cache_slot_scope"] == "no_metadata_no_cache_slots":
                required |= {"source_no_attention_metadata", "index_k_output_present", "topk_active_fill"}
        else:
            required.add("quantize_mqa")
    elif kind is KernelType.VECTOR and variant == "layernorm":
        required = {"affine", "epsilon"}
    elif kind is KernelType.VECTOR and variant == "mla_rope":
        required = {
            "rope_layout", "rope_type", "rope_theta", "rope_factor",
            "rope_original_max_position_embeddings", "rope_beta_fast",
            "rope_beta_slow", "rope_mscale", "rope_mscale_all_dim",
        }
    elif kind is KernelType.VECTOR and variant == "dsv41_save_compress_norm":
        required = {"state_old_lens", "state_new_lens", "ring_rows"}
        optional = {"source_component"}
        if ("source_component" in normalized
                and normalized["source_component"] != "vllm_0_30_v41_compressor_latent"):
            raise ValueError("V4.1 fused save/compress/norm requires its latent producer source identity")
        if launch is not None:
            required.add("source_component")
            if ("source_component" in normalized
                    and normalized["source_component"] != "vllm_0_30_v41_compressor_latent"):
                raise ValueError("V4.1 fused save/compress/norm physical launch requires its latent producer source identity")
    elif kind is KernelType.VECTOR and variant == "dsv4_short_context_topk":
        required = {"position_bytes"}
        optional = {"source_component", "mathematical_program"}
        if ("source_component" in normalized
                and normalized["source_component"] != "vllm_0_30_symbolic_v4_short_topk"):
            raise ValueError("V4 short-context fill requires its symbolic source identity")
        if launch is not None:
            required.add("source_component")
            if ("source_component" in normalized
                    and normalized["source_component"] != "vllm_0_30_symbolic_v4_short_topk"):
                raise ValueError("V4 short-context physical launch requires its symbolic source identity")
    elif kind is KernelType.VECTOR and variant in (
            "dsv32_draft_argmax", "dsv32_draft_id_cast", "dsv32_draft_row_select", "dsv32_draft_buffer_copy", "dsv32_draft_token_stack", "dsv32_draft_id_scatter", "dsv32_draft_prepare_next_ids", "dsv32_draft_prepare_sample_indices", "dsv32_draft_seq_rollback", "dsv32_draft_step_metadata"):
        required = {"sampling_source"}
        if variant == "dsv32_draft_row_select":
            required |= {"selection_role", "selected_indices"}
        elif variant == "dsv32_draft_buffer_copy":
            required.add("copy_role")
        elif variant == "dsv32_draft_id_scatter":
            required.add("selected_indices")
        elif variant in ("dsv32_draft_prepare_sample_indices", "dsv32_draft_seq_rollback"):
            required.add("index_preparation_mode")
        elif variant == "dsv32_draft_step_metadata":
            required.add("positions_alias_output")
    elif kind is KernelType.VECTOR and variant == "vllm_rejection_logits_materialize":
        required = {"sampling_source", "materialization_stage", "selected_indices"}
    elif kind is KernelType.VECTOR and variant == "vllm_attention_state_merge":
        required = {"mathematical_program", "output_lse"}
        optional = {"empty_prefix_rows", "empty_suffix_rows", "cuda_merge_views"}
    elif kind is KernelType.VECTOR and variant == "kimi_k3_nope_context":
        required = {"stage", "slot_mapping", "cache_capacity_tokens", "rms_norm_eps", "context_block_table"}
        optional = {"context_start", "context_length"}
    elif kind is KernelType.VECTOR and variant in K3_NOPE_VARIANTS:
        required = {"stage", "slot_mapping", "cache_capacity_tokens", "rms_norm_eps"}
        optional.add("source_math_reference")
    elif kind is KernelType.VECTOR and variant in ("kimi_k3_kda_prefill", "kimi_k3_kda_mixed", "kimi_k3_kda_context_prefill"):
        required = {"stage", "state_indices", "state_pool_slots", "query_start_loc", "has_initial_state", "gate_lower_bound"}
        optional.update(("packed_prefill", "k31_kda_reference"))
        if "source_component" in normalized:
            if normalized["stage"] == "chunk":
                if not _is_kda_chunk_source(kind, variant, normalized):
                    raise ValueError("KDA chunk requires its exact source component")
                required |= _KDA_CHUNK_SOURCE_FIELDS
            else:
                required.add("source_component")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_kda_decode":
        required = {"stage", "state_indices", "state_pool_slots", "gate_lower_bound"}
        optional.add("source_component")
        if "spec_depth" in normalized or ("source_component" in normalized
                and normalized["source_component"] == "vllm_0_30_kimi_k3_spec_decode"):
            required.update(("spec_depth", "query_start_loc", "num_accepted_tokens", "state_stride_bytes"))
    elif kind is KernelType.VECTOR and variant == "kimi_k3_situ":
        required = {"activation_beta", "activation_linear_beta"}
        optional.add("source_math_reference")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_attn_res":
        required = {"num_blocks", "block_write_idx", "block_capacity", "has_delta", "apply_output_norm"}
    elif kind is KernelType.VECTOR and variant == "vllm_plain_greedy_sample":
        required = {"sampling_source", "stage"}
        optional = {"source_num_compute_units", "source_max_threads_per_unit"}
    elif kind is KernelType.VECTOR and variant == "vllm_embedding_id_widen":
        required = {"embedding_source"}
        optional = {"copy_dispatch", "copy_input_contiguous"}
    elif kind is KernelType.VECTOR and variant == "vllm_masked_embedding":
        required = {"stage", "vocab_size", "tensor_parallel_size", "tensor_parallel_rank"}
        optional = {"mask_program"}
        if "mask_program" not in normalized:
            normalized["mask_program"] = "vllm_0_30"
    elif kind is KernelType.VECTOR and variant == "vllm_mtp_eager":
        required = {"operation", "model_execution_version"}
        operation = normalized["operation"]
        if operation == "argmax" and "source_argmax_zero_offset" in normalized:
            if normalized["source_argmax_zero_offset"] is not True or compute_dtype not in ("bf16", "fp32"):
                raise ValueError("MTP argmax zero-offset proof requires a BF16 or FP32 base view")
            optional |= {"source_argmax_zero_offset", "source_num_compute_units", "source_max_threads_per_unit"}
        if normalized["model_execution_version"] == "sglang_0_5_19":
            optional = {"eagle_source"}
            if "eagle_source" not in normalized:
                normalized["eagle_source"] = None
        if operation == "dspark_swa_indices":
            required |= {"num_speculative_tokens", "kv_lens"}
        elif operation in ("dspark_greedy_verify", "dspark_roundtrip_prepare"):
            required |= {"num_speculative_tokens", "accepted_drafts"}
        if operation == "eagle_tree_verify":
            required.add("accepted_drafts")
        elif operation == "eagle_eh_norm":
            required.add("epsilon")
        elif operation == "eagle_positions":
            optional.add("query_lens")
            if "query_lens" not in normalized:
                normalized["query_lens"] = (shape["width"],) * shape["rows"]
        elif operation == "eagle_topk1_finalize":
            required.add("write_draft_token")
        if operation in ("gather", "scatter"):
            required |= {"index_bytes", "selected_indices"}
            if normalized["model_execution_version"] == "vllm_0_30_0":
                optional.add("source_index_rank")
        elif operation in ("unary", "subtract", "stack") and "source_control_alignment" in normalized:
            alignment = normalized["source_control_alignment"]
            if (normalized["model_execution_version"] != "vllm_0_30_0" or type(alignment) is not int
                    or alignment not in ((16,) if operation == "stack" else (4, 8, 16))):
                raise ValueError("MTP control needs its pinned source operand alignment")
            required.add("source_control_alignment")
            if operation == "unary":
                required |= {"source_expression", "source_scalar"}
            if operation == "stack":
                optional.add("source_num_compute_units")
        elif operation == "masked_fill":
            required.add("masked_rows")
        elif operation == "rejection":
            required |= {"verified_tokens", "accepted_tokens"}
        elif operation == "prepare_next_padded":
            required |= {"vocab_size", "valid_sampled_counts", "discarded_rows"}
        elif operation == "step_metadata":
            required |= {"block_size", "max_model_len", "block_table_columns"}
    elif kind is KernelType.VECTOR and variant == "vllm_mtp_position_mask":
        required = {"stage", "model_execution_version", "masked_rows"}
    elif kind is KernelType.VECTOR and variant == "vllm_logits_gather_reorder":
        required = {"model_execution_version"}
    elif kind is KernelType.VECTOR and variant == "vllm_logits_fp32_cast":
        required = {"sampling_source"}
        optional = {"copy_dispatch", "copy_input_contiguous"}
    elif kind is KernelType.VECTOR and variant == "vllm_logits_row_select":
        required = {"model_execution_version", "index_source", "selected_indices"}
        optional = {"disable_index_broadcast", "torch213_index_aligned", "mathematical_program",
            "source_dummy_run", "source_component", "source_input_layout", "source_index_dtype"}
        if "source_dummy_run" in normalized:
            if (normalized["source_dummy_run"] is not True
                    or normalized["source_component"] != "vllm_0_30_dummy_logits_last_rows"
                    or normalized["source_input_layout"] != "contiguous"
                    or normalized["source_index_dtype"] != "int64"
                    or normalized["index_source"] != "dummy_logit_indices_int64"):
                raise ValueError("dummy logits indexing requires its actual contiguous INT64 source")
        if "mathematical_program" in normalized and (normalized["mathematical_program"] != "vllm_030_materialized_long_index"
                or normalized["model_execution_version"] != "vllm_0_30_0"
                or normalized["index_source"] != "query_start_loc_int32_to_int64"):
            raise ValueError("mathematical vLLM 0.30 logits selection requires materialized long indices")
    elif kind is KernelType.VECTOR and variant == "vocab_parallel_embedding":
        required = {"vocab_size", "tensor_parallel_size", "tensor_parallel_rank"}
        optional = {"owned_token_rows", "embedding_allocator_model", "embedding_sms", "source_owned_row_mask",
            "retained_weight_read_upper_bound"}
        if "embedding_allocator_model" in normalized:
            optional.add("embedding_distinct_rows")
        if "owned_token_rows" not in normalized:
            normalized["owned_token_rows"] = None
    elif kind is KernelType.VECTOR and variant in ("dsv32_moe_route", "kimi_moe_route", "kimi_k3_moe_route"):
        required = {"expert_id_selection", "routed_scaling_factor", "score_function",
                    "expert_group_count", "topk_group_count", "normalize_topk_probability"}
        if variant == "kimi_k3_moe_route":
            optional.add("routing_source")
        if variant in ("dsv32_moe_route", "kimi_moe_route"):
            optional = {"mathematical_program"}
            if "mathematical_program" not in normalized:
                normalized["mathematical_program"] = None
    elif kind is KernelType.VECTOR and variant == "dsv4_moe_route":
        required = {"expert_id_selection", "routed_scaling_factor"}
        optional = {"routing_source", "mathematical_program", "source_component"}
        if "mathematical_program" in normalized and (
                normalized["mathematical_program"] != "dsv4_route_source_v1"
                or "routing_source" not in normalized or normalized["routing_source"] is None):
            raise ValueError("mathematical V4 route requires its explicit source selection")
        if "routing_source" not in normalized:
            normalized["routing_source"] = None
        if launch is not None and launch.algorithm in (
                "vllm_dsv4_hash_top6_cuda_source_projection",
                "vllm_dsv4_top6_triton_source_projection"):
            required.add("source_component")
            if normalized.get("source_component") != "vllm_0_30_symbolic_v4_routing":
                raise ValueError(
                    "V4 modular routing physical launch requires its exact symbolic source identity")
    elif kind is KernelType.VECTOR and variant == "dsv4_inv_rope_fp8_quant":
        required = {"quant_group_size"}
        optional = {"source_component"}
        if ("source_component" in normalized
                and normalized["source_component"] != "vllm_0_30_symbolic_v4_inverse_rope"):
            raise ValueError("V4 inverse-RoPE requires its symbolic source identity")
        if launch is not None:
            required.add("source_component")
            if ("source_component" in normalized
                    and normalized["source_component"] != "vllm_0_30_symbolic_v4_inverse_rope"):
                raise ValueError("V4 inverse-RoPE physical launch requires its symbolic source identity")
    elif kind is KernelType.VECTOR and variant == "dsv4_indexer_q_rope_quant":
        required = set()
        optional = {"indexer_q_backend", "source_component"}
        if ("source_component" in normalized
                and normalized["source_component"]
                != "vllm_0_30_symbolic_v4_indexer_query"):
            raise ValueError("V4 indexer Q requires its symbolic source identity")
        if launch is not None:
            required.add("source_component")
            if (normalized.get("source_component")
                    != "vllm_0_30_symbolic_v4_indexer_query"):
                raise ValueError("V4 indexer Q physical launch requires its exact source identity")
    elif kind is KernelType.VECTOR and variant == "rope":
        required = {"is_neox", "key_present"}
    elif kind is KernelType.VECTOR and variant == "qkv_rmsnorm_rope":
        required = {"bias", "is_neox"}
    elif kind is KernelType.VECTOR and variant == "moe_fill":
        required = {"fill_role"}
    elif kind is KernelType.VECTOR and variant == "moe_cast":
        required = {"cast_role"}
    elif kind is KernelType.VECTOR and variant == "moe_swiglu":
        required = {"routed_rows"}
    elif (kind is KernelType.VECTOR
          and variant == "moe_compute_expert_tokens"):
        required = {"tokens_per_expert"}
    elif kind is KernelType.VECTOR and variant in (
            "moe_silu", "moe_mul", "moe_sum", "moe_reduce"):
        required = {"work_fraction"}
        if variant == "moe_sum":
            optional = {"routed_weights_dtype"}
            if "routed_weights_dtype" not in normalized:
                normalized["routed_weights_dtype"] = None
            if normalized["routed_weights_dtype"] not in (None, "fp32"):
                raise ValueError("moe_sum routed weights must be explicit FP32 or absent")
    elif kind is KernelType.VECTOR and variant == "reduce":
        required = {"reduction_factor"}
        if "operation" in normalized:
            required |= {"operation", "input_layout", "axis", "axis_dtype", "index_dtype"}
            if normalized["operation"] != "argmax":
                raise ValueError("the typed VECTOR/reduce operation must be argmax")
    elif kind is KernelType.VECTOR and variant == "gather":
        required = {
            "gather_factor", "index_count", "index_bytes", "scattered"}
        optional = {"materialized_output", "mathematical_program", "index_select_source", "materialization_source", "mla_q_concat_views", "torch213_copy_views", "torch213_embedding_sms"}
        if "torch213_embedding_sms" in normalized:
            optional.add("embedding_distinct_rows")
            if "embedding_distinct_rows" in normalized and (type(normalized["embedding_distinct_rows"]) is not int
                    or not 1 <= normalized["embedding_distinct_rows"] <= min(shape["rows"], shape["source_rows"])):
                raise ValueError("Torch embedding distinct rows must fit the input IDs and table")
        if "mla_q_concat_views" in normalized:
            optional.add("mla_q_concat_separate_inputs")
            if "mla_q_concat_separate_inputs" in normalized and type(normalized["mla_q_concat_separate_inputs"]) is not bool:
                raise TypeError("MLA Q concat input allocation identity requires a boolean")
        optional.add("deepgemm_scale_alignment")
        if "engram_lookup_layout" in normalized:
            optional.add("source_component")
            required.update(("engram_lookup_layout", "engram_local_heads", "materialized_output"))
            if launch is not None and launch.algorithm == "vllm_0_30_engram_uva_lookup":
                required.add("source_component")
                if ("source_component" not in normalized
                        or normalized["source_component"] != "vllm_0_30_v41_engram_uva_lookup"):
                    raise ValueError("Engram lookup requires its exact V4.1 UVA source identity")
            layout, heads, rows = (normalized[key] for key in ("engram_lookup_layout", "engram_local_heads", "index_count"))
            if (compute_dtype != "bf16" or shape["dtype_bytes"] != 2 or shape["element_count"] != 256 * rows
                    or type(heads) is not int or heads < 1 or 24 % heads or rows % heads
                    or normalized["gather_factor"] != 1 or normalized["scattered"] is not True
                    or normalized["materialized_output"] is not True
                    or not optional.isdisjoint(normalized.keys() - {"materialized_output", "source_component"})
                    or (layout, normalized["index_bytes"]) not in (("pure_text_hash_slice", 4), ("runner_uniform_int64", 8))
                    or layout == "runner_uniform_int64" and heads != 24):
                raise ValueError("Engram lookup needs physical index/output rows and a bound ownership mask")
        if "mla_context_page_tokens" in normalized:
            required |= {"mla_context_page_tokens", "mla_context_lengths", "mla_distinct_cache_rows", "materialized_output",
                         "model_execution_version", "source_component"}
            optional = {"mla_token_to_seq_rows"}
            token_map = "mla_token_to_seq_rows" in normalized
            expected_version = "vllm_0_27_1" if token_map else "vllm_0_30_0"
            expected_component = ("vllm_0_27_1_mla_token_gather" if token_map
                                  else "vllm_0_30_mla_context_gather")
            if (normalized["model_execution_version"] != expected_version
                    or normalized["source_component"] != expected_component):
                raise ValueError("MLA gather requires its exact source identity")
        elif "k3_context_key_heads" in normalized:
            required |= {"k3_context_key_heads", "k3_context_key_sms", "materialized_output",
                         "model_execution_version", "source_component", "source_stage",
                         "source_input_layout"}
            optional = set()
            if (normalized["model_execution_version"] != "vllm_0_30_0"
                    or normalized["source_component"] != "vllm_0_30_kimi_k3_mla"
                    or normalized["source_stage"] != "context_key_concat"
                    or normalized["source_input_layout"] != "aligned_16_unit_last_dim"):
                raise ValueError("K3 context keys require the exact vLLM 0.30 fused MLA source identity")
        elif "torch213_mla_cat_views" in normalized or "torch213_cat_views" in normalized:
            key = "torch213_cat_views" if "torch213_cat_views" in normalized else "torch213_mla_cat_views"
            required |= {key, "torch213_cat_sms", "materialized_output"}
            optional = set()
        elif "materialized_output" not in normalized:
            normalized["materialized_output"] = False
    elif kind is KernelType.VECTOR and variant == "gemm_reduce":
        required = {"split_k"}
        optional = {"source_gemm_runtime", "source_gemm_shape"}
        if launch is not None and launch.algorithm in PACKED_SPLIT_K_REDUCERS:
            required.add("source_gemm_shape")
            optional = set()
        elif (("source_gemm_runtime" in normalized) != ("source_gemm_shape" in normalized)
                and not (compute_dtype == "bf16" and "source_gemm_shape" in normalized
                    and "source_gemm_runtime" not in normalized)):
            raise ValueError("aggregate reducer requires both runtime and parent GEMM shape")
        if "source_gemm_shape" in normalized:
            parent = normalized["source_gemm_shape"]
            if (not isinstance(parent, Mapping) or set(parent) != {"b", "m", "n", "k"}
                    or any(type(value) is not int or value <= 0 for value in parent.values())
                    or parent["b"] * parent["m"] * parent["n"] != shape["element_count"]):
                raise ValueError("aggregate reducer parent shape disagrees with output elements")
    elif kind is KernelType.VECTOR and variant == "fp8_group_quant":
        required = {"group_size"}
        optional = {"source_program", "input_resource"}
        if "input_resource" not in normalized:
            normalized["input_resource"] = "dram"
        if normalized["input_resource"] not in ("dram", "buffer"):
            raise ValueError("FP8 quantizer input resource must be dram or buffer")
        if "source_program" not in normalized:
            normalized["source_program"] = None
        if normalized["source_program"] == "kimi_k31_fused_q_quant_weight_fold":
            optional.add("source_projection_scope")
    elif kind is KernelType.VECTOR and variant == "gemm_elementwise":
        required = set()
    elif kind in (KernelType.GEMM, KernelType.EAGER_ATTN):
        required = set()
        optional = {"helper_launch"}
    elif kind is KernelType.VECTOR and variant in {
            "rmsnorm", "add_rmsnorm", "rotary", "activation",
            "silu", "softmax", "flash_mla_metadata", "fa3_prepare_varlen",
            "moe_init_routing", "moe_init_routing_v2",
            "moe_init_routing_v3",
            "moe_finalize_routing",
            "moe_transpose", "moe_cast", "moe_range", "moe_topk",
            "moe_softmax", "moe_gating", "moe_gating_topk", "moe_abs",
            "moe_token_unpermute", "moe_act_and_mul",
            "moe_align", "moe_align_opt_128", "moe_align_small_batch",
            "moe_count_and_sort", "moe_routing_weight_norm", "moe_routing_weight_scale",
            "moe_routed_id_extent", "moe_expert_map_lookup",
            "moe_router_logit_cast", "moe_routed_id_widen", "moe_enable_if",
            "dsv32_fused_norm_rope", "dsv32_fused_q", "dsv4_q_kv_rmsnorm", "dsv4_mtp_input_norm", "dsv32_eh_norm", "dsv32_embed_eh_norm", "dsv32_embed_norm",
            "mhc_pre", "mhc_post_pre", "mhc_prenorm", "mhc_prenorm_broadcast", "mhc_post_prenorm",
            "mhc_pre_norm", "mhc_pre_norm_broadcast", "mhc_post", "hc_head",
    }:
        required = set()
        if variant in ("rmsnorm", "add_rmsnorm") and "input_materialization" in normalized:
            optional.update(NORM_INPUT_MATERIALIZATION_FIELDS)
        if variant in ("dsv32_eh_norm", "dsv32_embed_eh_norm") and "source_eh_norm_program" in normalized:
            optional.add("source_eh_norm_program")
            if (normalized["source_eh_norm_program"] != "vllm_0_30_triton_3_7_1_sm90_h6144"
                    or shape["hidden"] != 6144 or compute_dtype != "bf16"):
                raise ValueError("invalid SM90 GLM EH norm source")
        if kind is KernelType.VECTOR and variant in ("mhc_post", "mhc_post_prenorm", "mhc_prenorm",
                "mhc_prenorm_broadcast", "mhc_pre_norm"):
            optional.add("v41_tilelang_stage")
            if "v41_tilelang_stage" in normalized and normalized["v41_tilelang_stage"] is not True:
                raise ValueError("V4.1 TileLang execution requires its explicit source marker")
        if kind is KernelType.VECTOR and variant in ("mhc_post", "mhc_post_prenorm", "mhc_pre_norm"):
            optional.add("v4_tilelang_stage")
            if "v4_tilelang_stage" in normalized and (normalized["v4_tilelang_stage"] is not True
                    or "v41_tilelang_stage" in normalized or "delayed_pre_mix" in normalized
                    or "mathematical_program" in normalized):
                raise ValueError("ordinary V4 TileLang requires its undelayed source stage")
        if (variant in ("mhc_post", "mhc_post_prenorm", "mhc_pre_norm", "mhc_prenorm", "mhc_prenorm_broadcast")
                and "roofline_memory_scope" in normalized and (
                    "v4_tilelang_stage" in normalized or "v41_tilelang_stage" in normalized
                    or "source_prenorm_backend" in normalized and normalized["source_prenorm_backend"] in ("deep_gemm", "tilelang"))):
            if normalized["roofline_memory_scope"] not in ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs"):
                raise ValueError("mHC Roofline requires an explicit GPU cache scope")
            optional.add("roofline_memory_scope")
        if kind is KernelType.VECTOR and variant == "mhc_pre_norm":
            optional.add("delayed_pre_mix")
            if "delayed_pre_mix" in normalized and normalized["delayed_pre_mix"] not in ("embedding_identity", "carried"):
                raise ValueError("delayed mHC norm requires identity or a carried FP32 mix")
        if kind is KernelType.VECTOR and variant in ("mhc_post", "hc_head"):
            optional.add("mathematical_program")
        if kind is KernelType.VECTOR and variant in ("moe_align", "moe_align_small_batch", "moe_count_and_sort"):
            optional = {"alignment_block_size", "alignment_capacity", "tokens_per_expert"}
            routed = shape["tokens"]
            prepared = "source_moe_implementation" in normalized
            if prepared:
                caller = normalized["source_moe_implementation"]
                if (variant == "moe_align_small_batch" or caller not in ("fused_experts_impl", "modular_triton")
                        or (caller == "fused_experts_impl") != ("owned_experts" in normalized)
                        or not optional <= normalized.keys()):
                    raise ValueError("prepared alignment requires its caller, W1 context and matching expert map")
                if "source_valid_tokens" in normalized:
                    routed = normalized["source_valid_tokens"]
                    if type(routed) is not int or not 0 < routed < shape["tokens"]:
                        raise ValueError("prepared alignment requires a positive live prefix before masked rows")
            if optional & normalized.keys():
                if not optional <= normalized.keys():
                    raise ValueError("expert alignment needs a complete W1 allocation and routing context")
                counts = normalized["tokens_per_expert"]
                if (not isinstance(counts, (list, tuple)) or len(counts) != shape["experts"]
                        or any(type(n) is not int or n < 0 for n in counts)
                        or sum(counts) != routed * shape["topk"] or prepared and max(counts) > routed):
                    raise ValueError("expert alignment must conserve the local routed-token histogram")
                if any(type(normalized[name]) is not int or normalized[name] <= 0
                        for name in ("alignment_block_size", "alignment_capacity")):
                    raise ValueError("expert alignment block and capacity must be positive integers")
                block_m = normalized["alignment_block_size"]
                if sum(-(-count // block_m) * block_m for count in counts) > normalized["alignment_capacity"]:
                    raise ValueError("expert alignment capacity cannot hold the declared per-expert padded routes")
                normalized["tokens_per_expert"] = tuple(counts)
            if "owned_experts" in normalized:
                owned = normalized["owned_experts"]
                if (not optional <= normalized.keys() or not isinstance(owned, (tuple, list))
                        or not owned or any(type(e) is not int or not 0 <= e < shape["experts"] for e in owned)
                        or len(set(owned)) != len(owned)):
                    raise ValueError("mapped alignment requires the owned expert IDs and complete routing context")
                optional.add("owned_experts")
                normalized["owned_experts"] = tuple(owned)
            if prepared:
                optional.update(("source_moe_implementation", "source_valid_tokens"))
    else:
        raise ValueError(
            f"unhandled {kind.value}/{variant} attribute contract")
    if kind is KernelType.VECTOR and variant == "moe_init_routing" and "active_num" in normalized:
        optional.add("active_num")
        if "tokens_per_expert" in normalized:
            counts = normalized["tokens_per_expert"]
            if (not isinstance(counts, (tuple, list)) or len(counts) != shape["experts"]
                    or any(type(n) is not int or n < 0 for n in counts) or sum(counts) != shape["tokens"] * shape["topk"]):
                raise ValueError("legacy InitRouting requires a conserving routing histogram")
            optional.add("tokens_per_expert")
            normalized["tokens_per_expert"] = tuple(counts)
        if (type(normalized["active_num"]) is not int or normalized["active_num"] != shape["tokens"] * shape["topk"]
                or "mathematical_program" in normalized or "model_input_shape" in normalized
                or compute_dtype != "bf16"):
            raise ValueError("legacy InitRouting requires the unpadded full route extent")
    if kind is KernelType.VECTOR and variant == "fa3_prepare_varlen":
        optional.update({"source_program", "num_splits_static"})
        # The upper bound is a runtime source argument, distinct from the
        # prepared per-request split result. Unknown bounds remain unpriced.
        if "num_splits_static" not in normalized:
            normalized["num_splits_static"] = None
        split_bound = normalized["num_splits_static"]
        if (split_bound is not None
                and (type(split_bound) is not int or split_bound <= 0)):
            raise ValueError("FA3 prepare num_splits_static must be positive or None")
        if "source_program" in normalized:
            required |= {"use_dynamic_split", "head_swizzle"}
            if (compute_dtype != "int32" or not required.issubset(normalized)
                    or type(normalized["use_dynamic_split"]) is not bool
                    or type(normalized["head_swizzle"]) is not bool):
                raise ValueError("FA3 prepare requires INT32 and explicit metadata vector flags")
    if kind is KernelType.VECTOR and variant in ("elementwise", "elementwise_pytorch_vec4"):
        optional.add("mathematical_program")
        if ("mathematical_program" in normalized
                and normalized["mathematical_program"] == "vllm_0_30_fa3_aot_tail_clear"):
            if (variant != "elementwise"
                    or normalized["mathematical_program"] != "vllm_0_30_fa3_aot_tail_clear"
                    or compute_dtype != "int32" or not required.issubset(normalized)
                    or normalized["operation"] != "fill"
                    or type(normalized["reads"]) is not int or normalized["reads"] != 0
                    or type(normalized["writes"]) is not int or normalized["writes"] != 1):
                raise ValueError("FA3 AOT metadata clear requires the declared INT32 fill mathematical program")
    if (kind is KernelType.VECTOR and "roofline_memory_scope" in normalized
            and (variant == "kimi_k3_kda_decode" or variant in _KDA_CHUNK_VARIANTS)):
        if (_is_kda_chunk_source(kind, variant, normalized) or normalized["roofline_memory_scope"]
                not in ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs")):
            raise ValueError("KDA Roofline memory scope requires a caller stage and known cache scope")
        optional.add("roofline_memory_scope")
    if kind is KernelType.GEMM and variant in ("gemm", "batched_gemm") and "roofline_memory_scope" in normalized:
        optional.add("roofline_memory_scope")
        if normalized["roofline_memory_scope"] not in ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs"):
            raise ValueError("invalid GPU GEMM Roofline memory scope")
    if (kind is KernelType.VECTOR and variant == "vllm_plain_greedy_sample" and "roofline_memory_scope" in normalized):
        if (normalized["stage"] != "argmax" or compute_dtype != "fp32"
                or normalized["roofline_memory_scope"] not in ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs")):
            raise ValueError("argmax Roofline cache scope requires FP32 argmax and a known cache scope")
        optional.add("roofline_memory_scope")
    if (kind is KernelType.FUSED_MOE and "roofline_memory_scope" in normalized
            and (variant == "kimi_k3_marlin_experts" or variant == "routed_experts"
                and "swiglu_limit" in normalized and normalized["swiglu_limit"] is not None
                and normalized["expert_parallel_size"] == 1 and "mathematical_program" not in normalized)):
        if normalized["roofline_memory_scope"] not in (
                "initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs"):
            raise ValueError("Marlin expert Roofline requires a declared input and output cache scope")
        optional.add("roofline_memory_scope")
    if kind is KernelType.KV_CACHE and variant in (
            "paged_kv_cache", "dsv4_compressor_state_cache", "dsv4_compressed_state_cache", "dsv4_qnorm_rope_kv_insert"):
        optional.add("roofline_memory_scope")
        if ("roofline_memory_scope" in normalized and normalized["roofline_memory_scope"] not in
                ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs")):
            raise ValueError("invalid KV cache Roofline memory scope")
        if variant == "dsv4_compressor_state_cache" and "ape_phase_count" in normalized:
            required.update(("ape_phase_count", "distinct_state_slots"))
            if "distinct_state_slots" not in normalized:
                raise ValueError("V4 partial-state binding requires a distinct slot count")
            phase, slots = normalized["ape_phase_count"], normalized["distinct_state_slots"]
            ratio = 128 if shape["state_bytes"] == 4096 else 4
            if (type(phase) is not int or not 1 <= phase <= min(shape["seq_len"], ratio)
                    or type(slots) is not int or not 1 <= slots <= shape["seq_len"]):
                raise ValueError("V4 partial-state APE phase and slot counts exceed the call")
        if variant == "dsv4_compressed_state_cache" and "disjoint_request_page_rows" in normalized:
            page_rows = normalized["disjoint_request_page_rows"]
            if (type(page_rows) is not int or page_rows <= 0 or page_rows % 4
                    or shape["compress_ratio"] == 128 and page_rows != 8):
                raise ValueError("invalid request-disjoint V4 state pages")
            optional.add("disjoint_request_page_rows")
    if (kind is KernelType.VECTOR and "roofline_memory_scope" in normalized
            and variant in ("vllm_attention_state_merge", "kimi_k3_moe_route", "dsv32_moe_route", "kimi_moe_route",
                            "kimi_k3_situ", "kimi_k3_attn_res")):
        if normalized["roofline_memory_scope"] not in ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs"):
            raise ValueError("invalid source vector Roofline memory scope")
        optional.add("roofline_memory_scope")
    if kind is KernelType.VECTOR and variant in V4_VECTOR_ROOFLINE_LAUNCHES and "roofline_memory_scope" in normalized:
        optional.add("roofline_memory_scope")
        if normalized["roofline_memory_scope"] not in ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs"):
            raise ValueError("invalid V4 source vector Roofline memory scope")
    if kind is KernelType.VECTOR and variant == "fp8_group_quant" and "roofline_memory_scope" in normalized:
        optional.add("roofline_memory_scope")
        if normalized["roofline_memory_scope"] not in ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs"):
            raise ValueError("invalid FP8 group quantizer Roofline memory scope")
    if (kind is KernelType.VECTOR and "roofline_memory_scope" in normalized and (
            variant in ("rmsnorm", "add_rmsnorm", "silu", "elementwise", "elementwise_pytorch_vec4")
            or variant == "vocab_parallel_embedding" and "embedding_allocator_model" in normalized
            or variant == "vllm_logits_row_select" and ("torch213_index_aligned" in normalized
                or "source_dummy_run" in normalized)
            or variant == "gather" and {"torch213_embedding_sms", "torch213_copy_views", "mla_q_concat_views"} & normalized.keys()
            or variant == "vllm_logits_gather_reorder" and normalized["model_execution_version"] == "vllm_0_30_0")):
        optional.add("roofline_memory_scope")
        if (normalized["roofline_memory_scope"] not in ("initial_residency_unknown", "cold_inputs", "cold_inputs_dram_outputs")
                or compute_dtype not in ("bf16", "fp16", "fp32")
                or variant in ("elementwise", "elementwise_pytorch_vec4") and normalized["operation"] not in ("add", "mul")):
            raise ValueError("vector Roofline cache scope requires a supported floating point operator")
    if kind is KernelType.VECTOR and variant in ("moe_init_routing_v2", "moe_init_routing_v3") and "tokens_per_expert" in normalized:
        optional.add("tokens_per_expert")
        counts = normalized["tokens_per_expert"]
        if (not isinstance(counts, (list, tuple)) or len(counts) != shape["experts"]
                or any(type(n) is not int or n < 0 for n in counts) or sum(counts) != shape["tokens"] * shape["topk"]):
            raise ValueError("full-range routing requires a complete nonnegative expert histogram")
        normalized["tokens_per_expert"] = tuple(counts)
    if kind is KernelType.VECTOR and variant == "moe_gating_topk" and "emit_router_output" in normalized:
        optional.add("emit_router_output")
        if type(normalized["emit_router_output"]) is not bool:
            raise TypeError("CANN gating emit_router_output must be a boolean")
        if "source_program" in normalized:
            source_fields = {"source_program", "normalize_topk_probability", "mathematical_program", "stage"}
            optional.update(source_fields)
            if (not source_fields.issubset(normalized)
                    or normalized["source_program"] != "vllm_0_18_bf16_softmax_topk"
                    or normalized["mathematical_program"] != "bf16_softmax_topk_public_math_v1"
                    or normalized["stage"] != "route"
                    or type(normalized["normalize_topk_probability"]) is not bool
                    or normalized["emit_router_output"] is not False
                    or compute_dtype != "bf16"):
                raise ValueError("CANN source gating requires its exact vLLM0.18 two-output route contract")
    if (kind in (KernelType.VECTOR, KernelType.KV_CACHE) and "source_projection_scope" in normalized
            and "mathematical_program" in normalized
            and normalized["mathematical_program"] == "dense_bf16_source_flops_bytes_v1"):
        if normalized["source_projection_scope"] != "specification_roofline":
            raise ValueError("dense BF16 projection requires explicit specification Roofline scope")
        optional.add("source_projection_scope")
    dense_fp16_variants = {"gather", "rmsnorm", "add_rmsnorm", "silu", "rotary"}
    if ((kind is KernelType.VECTOR and variant in dense_fp16_variants)
            or (kind is KernelType.KV_CACHE and variant == "paged_kv_cache")):
        optional.add("mathematical_program")
        if ("mathematical_program" in normalized
                and normalized["mathematical_program"] in (
                    "dense_fp16_source_flops_bytes_v1", "dense_bf16_source_flops_bytes_v1")):
            source_dtype = {"dense_fp16_source_flops_bytes_v1": "fp16",
                "dense_bf16_source_flops_bytes_v1": "bf16"}[normalized["mathematical_program"]]
            if compute_dtype != source_dtype:
                raise ValueError(f"dense {source_dtype.upper()} source math requires homogeneous {source_dtype.upper()} storage")
            if variant == "silu" and "swiglu_limit" in normalized and normalized["swiglu_limit"] is not None:
                raise ValueError("dense FP16 source math requires ordinary unclamped SiLU/mul")
            if kind is KernelType.VECTOR and variant == "rotary":
                rotary_fields = {"seq_len", "head_dim", "num_query_heads", "num_kv_heads"}
                if (not rotary_fields.issubset(shape) or shape["element_count"] != shape["seq_len"]
                        * (shape["num_query_heads"] + shape["num_kv_heads"]) * shape["head_dim"]):
                    raise ValueError("dense FP16 RoPE math requires its complete full-head Q/K source geometry")
            if kind is KernelType.KV_CACHE:
                if (not required.issubset(normalized) or normalized["kv_cache_dtype"] != "auto"
                        or normalized["cache_storage_matches_input"] is not True
                        or normalized["slot_mapping_all_valid"] is not True):
                    raise ValueError("dense FP16 KV source math requires matching auto cache storage and valid slots")
        elif "mathematical_program" in normalized and variant != "gather":
            raise ValueError("unsupported dense source mathematical program")
    if kind is KernelType.VECTOR and variant in ("moe_init_routing", "moe_abs", "moe_token_unpermute") and "mathematical_program" in normalized:
        required.update(("mathematical_program", "local_experts", "expert_parallel_size", "routed_rows"))
        if (normalized["mathematical_program"] != "ascend_0_18_moe_dispatch_math_v1"
                or "local_experts" not in normalized or type(normalized["local_experts"]) is not int
                or "expert_parallel_size" not in normalized
                or type(normalized["expert_parallel_size"]) is not int
                or normalized["expert_parallel_size"] <= 0
                or normalized["local_experts"] * normalized["expert_parallel_size"] != shape["experts"]
                or "routed_rows" not in normalized or type(normalized["routed_rows"]) is not int
                or not 0 <= normalized["routed_rows"] <= shape["tokens"] * shape["topk"]):
            raise ValueError("Ascend0.18 dispatch requires evenly partitioned local expert/count metadata")
    if kind is KernelType.VECTOR and variant == "moe_topk":
        optional.update(("source_program", "normalize_topk_probability", "mathematical_program"))
        if "source_program" in normalized:
            if (normalized["source_program"] not in ("vllm_0_30_bf16_softmax_topk", "vllm_0_18_bf16_softmax_topk", "vllm_0_24_bf16_softmax_topk", "vllm_0_11_fp32_softmax_topk", "vllm_0_11_fp32_sigmoid_bias_topk",
                    *GROUPED_SIGMOID_LOGITS)
                    or "normalize_topk_probability" not in normalized
                    or type(normalized["normalize_topk_probability"]) is not bool):
                raise ValueError("source softmax top-k requires its explicit program and boolean normalization")
            if normalized["source_program"] == "vllm_0_18_bf16_softmax_topk":
                required.add("stage")
                if "stage" not in normalized or normalized["stage"] not in ("route", "owner_mask"):
                    raise ValueError("Ascend softmax routing requires its route or owner_mask stage")
        elif "normalize_topk_probability" in normalized:
            raise ValueError("top-k normalization requires an explicit source program")
        if ("source_program" in normalized
                and normalized["source_program"] in GROUPED_SIGMOID_LOGITS):
            grouped_fields = {"expert_group_count", "topk_group_count", "routed_scaling_factor"}
            required.update(grouped_fields | {"mathematical_program"})
            optional.update(grouped_fields)
            if normalized["source_program"] == "sglang_0_5_19_fp32_sigmoid_bias_grouped_topk":
                required.add("fused_shared_experts")
                if "fused_shared_experts" not in normalized or type(normalized["fused_shared_experts"]) is not int or normalized["fused_shared_experts"] != 1:
                    raise ValueError("SGLang grouped routing requires its one fused shared expert output slot")
            if not grouped_fields <= normalized.keys():
                raise ValueError("DSV3 grouped top-k requires explicit group and scaling declarations")
            if (type(normalized["expert_group_count"]) is not int or normalized["expert_group_count"] != 8
                    or type(normalized["topk_group_count"]) is not int or normalized["topk_group_count"] != 4
                    or shape["experts"] != 256 or shape["topk"] != 8):
                raise ValueError("DSV3 grouped top-k requires 256 experts, top8 and 4 of 8 groups")
            scale = normalized["routed_scaling_factor"]
            if (type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0):
                raise ValueError("DSV3 grouped top-k requires a finite positive source scale")
        if "mathematical_program" in normalized:
            if "source_program" not in normalized:
                raise ValueError("mathematical top-k requires an explicit source program")
            program = normalized["source_program"]
            if program in ("vllm_0_30_bf16_softmax_topk", "vllm_0_18_bf16_softmax_topk", "vllm_0_24_bf16_softmax_topk", "vllm_0_11_fp32_softmax_topk"):
                valid = (normalized["mathematical_program"] == ("fp32_softmax_topk_flops_bytes_v1"
                    if program == "vllm_0_11_fp32_softmax_topk" else "bf16_softmax_topk_public_math_v1"
                    if program in ("vllm_0_18_bf16_softmax_topk", "vllm_0_24_bf16_softmax_topk") else "bf16_softmax_topk_flops_bytes_v1")
                    and shape["experts"] in (2, 128))
                if not valid:
                    raise ValueError("mathematical softmax top-k requires the explicit 2/128-expert source program")
            elif program == "vllm_0_11_fp32_sigmoid_bias_topk":
                valid = normalized["mathematical_program"] == "fp32_sigmoid_bias_topk_flops_bytes_v1"
            elif program in GROUPED_SIGMOID_LOGITS:
                valid = normalized["mathematical_program"] == f"{GROUPED_SIGMOID_LOGITS[program]}_sigmoid_bias_grouped_topk_flops_bytes_v1"
            else:
                raise AssertionError("unhandled explicit top-k source")
            if not valid or not 0 < shape["topk"] <= shape["experts"]:
                raise ValueError("mathematical top-k requires its matching source program and valid expert extent")
    if kind is KernelType.VECTOR and variant == "dsv4_mtp_input_norm":
        required.add("epsilon")
        if "epsilon" in normalized:
            epsilon = normalized["epsilon"]
            if (type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0):
                raise ValueError("V4 NextN norm requires its positive finite source epsilon")
            normalized["epsilon"] = float(epsilon)
    cann_norm = (kind is KernelType.VECTOR and variant in ("rmsnorm", "add_rmsnorm")
        and "source_storage_profile" in normalized)
    if cann_norm:
        optional.add("source_storage_profile")
        if (normalized["source_storage_profile"] != "vllm_ascend_cann"
                or "mathematical_program" not in normalized
                or normalized["mathematical_program"] != "dense_fp16_source_flops_bytes_v1"
                or "epsilon" not in normalized or normalized["epsilon"] is None):
            raise ValueError("CANN FP16 normalization requires its source math and explicit epsilon")
    if kind is KernelType.VECTOR and (variant in ("rmsnorm", "dsv4_q_kv_rmsnorm") or cann_norm):
        optional.add("epsilon")
        if variant == "dsv4_q_kv_rmsnorm":
            optional.add("source_component")
            if ("source_component" in normalized
                    and normalized["source_component"]
                    != "vllm_0_30_symbolic_v4_qkv_norm"):
                raise ValueError(
                    "V4 fused Q/KV norm requires its symbolic source identity")
            if launch is not None:
                required.add("source_component")
                if ("source_component" not in normalized
                        or normalized["source_component"]
                        != "vllm_0_30_symbolic_v4_qkv_norm"):
                    raise ValueError(
                        "V4 fused Q/KV norm requires its exact source identity")
        if "epsilon" not in normalized:
            normalized["epsilon"] = None
        epsilon = normalized["epsilon"]
        if epsilon is not None:
            if (isinstance(epsilon, bool) or not isinstance(epsilon, (int, float))
                    or not math.isfinite(epsilon) or epsilon <= 0):
                raise ValueError(f"VECTOR/{variant} epsilon must be positive finite or None")
            normalized["epsilon"] = float(epsilon)
    if kind is KernelType.VECTOR and variant in ("mhc_pre", "mhc_post_pre"):
        required = {"mathematical_program", "sinkhorn_iters"}
        optional.add("scenario_v41_pre_mix")
        if ("scenario_v41_pre_mix" in normalized
                and (normalized["scenario_v41_pre_mix"] not in ("embedding_identity", "carried")
                     or variant == "mhc_post_pre" and normalized["scenario_v41_pre_mix"] != "carried")):
            raise ValueError("V4.1 mHC pre-mix must bind the carried or initial embedding role")
        if (not required.issubset(normalized) or normalized["mathematical_program"] != "vllm_mhc_wrapper_math_v1"
                or type(normalized["sinkhorn_iters"]) is not int or normalized["sinkhorn_iters"] < 1):
            raise ValueError("mHC wrapper requires its mathematical program and positive Sinkhorn iterations")
    if kind is KernelType.VECTOR and variant in ("mhc_prenorm", "mhc_prenorm_broadcast"):
        optional.add("source_prenorm_backend")
        if "source_prenorm_backend" not in normalized:
            normalized["source_prenorm_backend"] = None
        backend = normalized["source_prenorm_backend"]
        if backend not in (None, "tilelang", "deep_gemm"):
            raise ValueError("mHC source_prenorm_backend must be tilelang, deep_gemm or None")
        if "delayed_pre_mix" in normalized:
            optional.add("delayed_pre_mix")
            if normalized["delayed_pre_mix"] not in ("embedding_identity", "carried"):
                raise ValueError("delayed mHC prenorm requires identity or a carried FP32 mix")
        if "v41_delayed_projection" in normalized:
            optional.add("v41_delayed_projection")
            if normalized["v41_delayed_projection"] is not True or variant != "mhc_prenorm_broadcast":
                raise ValueError("delayed narrow projection requires the first V4.1 layer")
        if backend == "tilelang" and (variant == "mhc_prenorm_broadcast" and "v41_delayed_projection" not in normalized or shape["n_splits"] != 1):
            raise ValueError("mHC TileLang prenorm requires optional nonbroadcast single-partial source")
    if kind is not KernelType.FLASH_ATTN:
        present_graph_domain_fields = graph_token_domain_fields & set(
            normalized)
        if present_graph_domain_fields:
            if present_graph_domain_fields != graph_token_domain_fields:
                raise ValueError(
                    f"{kind.value}/{variant} graph token domains must be "
                    f"complete: present={sorted(present_graph_domain_fields)}")
            logical_tokens = normalized["graph_logical_tokens"]
            model_input_tokens = normalized["graph_model_input_tokens"]
            runtime_mode = normalized["graph_runtime_mode"]
            for name, value in (
                    ("graph_logical_tokens", logical_tokens),
                    ("graph_model_input_tokens", model_input_tokens)):
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(
                        f"{kind.value}/{variant} {name} must be an integer")
                if value <= 0:
                    raise ValueError(
                        f"{kind.value}/{variant} {name} must be positive")
            if model_input_tokens < logical_tokens:
                raise ValueError(
                    f"{kind.value}/{variant} model-input tokens cannot "
                    "shrink logical work")
            if runtime_mode not in ("NONE", "FULL", "PIECEWISE"):
                raise ValueError(
                    f"{kind.value}/{variant} graph_runtime_mode is invalid")
            if runtime_mode == "NONE" and logical_tokens != model_input_tokens:
                raise ValueError(
                    f"{kind.value}/{variant} eager execution cannot carry "
                    "graph padding")
            model_input_shape = normalized["model_input_shape"]
            if not isinstance(model_input_shape, Mapping):
                raise TypeError(
                    f"{kind.value}/{variant} model_input_shape must be a mapping")
            # ``elements`` is a normalized alias for VECTOR element_count and
            # ``tok`` is synthesized from ``rows`` only for normalization
            # variants.  model-input shape records the pre-normalization
            # launch ABI, so it retains a source ``tok`` for activation/Silu
            # but does not need the normalization-only alias.
            derived_shape_fields = {"dtype_bytes", "elements"}
            if (kind is KernelType.VECTOR
                    and variant in ("rmsnorm", "add_rmsnorm")):
                derived_shape_fields.add("tok")
            expected_shape_fields = set(shape) - derived_shape_fields
            if set(model_input_shape) != expected_shape_fields:
                raise ValueError(
                    f"{kind.value}/{variant} model_input_shape fields must "
                    "match the effective shape")
            normalized_model_input_shape = {}
            for name, value in model_input_shape.items():
                if isinstance(value, bool) or not isinstance(value, int):
                    raise TypeError(
                        f"{kind.value}/{variant} model_input_shape values "
                        "must be integers")
                if value <= 0:
                    raise ValueError(
                        f"{kind.value}/{variant} model_input_shape values "
                        "must be positive")
                if value < shape[name]:
                    raise ValueError(
                        f"{kind.value}/{variant} model_input_shape cannot "
                        "shrink effective dimensions")
                normalized_model_input_shape[name] = value
            normalized["model_input_shape"] = _immutable_mapping(
                normalized_model_input_shape)
            optional |= graph_token_domain_fields
    if kind is KernelType.VECTOR and variant in ("dsv32_moe_route", "kimi_moe_route"):
        optional.add("source_projection_scope")
        if ("source_projection_scope" in normalized
                and normalized["source_projection_scope"] not in ("a800_tp1_target_representative_layers_v1", "a800_tp8_pp4_ep8_glm_source_v1", "a800_tp8_pp2_ep8_kimi_source_v1", "a800_tp1_kimi_source_v1", "vllm_0_30_glm_pcp_source_v1")):
            raise ValueError("target structural route requires its exact source projection scope")
        if ("source_projection_scope" in normalized
                and normalized["source_projection_scope"] in ("a800_tp8_pp4_ep8_glm_source_v1", "vllm_0_30_glm_pcp_source_v1")
                and variant != "dsv32_moe_route"):
            raise ValueError("GLM pipeline source scope cannot authorize another model's router")
        if ("source_projection_scope" in normalized
                and normalized["source_projection_scope"] in ("a800_tp8_pp2_ep8_kimi_source_v1", "a800_tp1_kimi_source_v1")
                and variant != "kimi_moe_route"):
            raise ValueError("Kimi pipeline source scope cannot authorize another model's router")
    if kind is KernelType.GEMM:
        optional.add("source_projection_scope")
        optional.add("source_gemm_runtime")
        if "source_projection_scope" in normalized:
            if (normalized["source_projection_scope"] not in ("a800_tp1_target_representative_layers_v1", "a800_tp8_pp4_ep8_glm_source_v1", "vllm_0_30_glm_pcp_source_v1", "specification_roofline")
                    or variant != "gemm" or compute_dtype != "bf16"
                    or "output_dtype" not in normalized or normalized["output_dtype"] != "fp32"):
                raise ValueError("target structural GEMM scope requires plain BF16 A/B and FP32 C")
        # None is the schema-defined homogeneous-output mode, so a dtype
        # change of a normalized KernelSpec keeps its output tied to input.
        # Explicit mixed output must survive such copies without inference.
        optional.add("output_dtype")
        if "output_dtype" not in normalized:
            normalized["output_dtype"] = None
        # Schema-defined beta: ordinary value 0 (numeric or lexical).  The
        # boundary normalizes equivalent representations once so a non-zero
        # beta can never alias the beta=0 row downstream.  A bool is
        # rejected before any ordinary-alias test because ``False == 0``
        # in Python would otherwise let it slip through as the ordinary
        # value; True is likewise not a numeric beta.
        optional.add("beta")
        if "beta" not in normalized:
            normalized["beta"] = 0
        beta = normalized["beta"]
        if isinstance(beta, bool):
            raise ValueError(
                "GEMM beta must be a non-negative finite number, not bool")
        if beta is None or beta == "" or beta == "0" or beta == 0:
            normalized["beta"] = 0
        elif isinstance(beta, str):
            try:
                beta_value = float(beta)
            except ValueError:
                raise ValueError("GEMM beta must be a decimal string") from None
            if not math.isfinite(beta_value) or beta_value < 0:
                raise ValueError("GEMM beta must be a non-negative finite decimal")
            # Preserve integer-valued decimals as ints so downstream key
            # projections (e.g. the H200 v6 typed beta suffix) see "1"
            # rather than "1.0"; the typed key stores a canonical decimal.
            if beta_value.is_integer():
                beta_value = int(beta_value)
            normalized["beta"] = beta_value
        elif isinstance(beta, (int, float)):
            if not math.isfinite(beta) or beta < 0:
                raise ValueError("GEMM beta must be a non-negative finite number")
            if isinstance(beta, float) and beta.is_integer():
                beta = int(beta)
            normalized["beta"] = beta
        else:
            raise ValueError("GEMM beta must be a non-negative finite number or decimal string")
        output_dtype = normalized["output_dtype"]
        if "source_gemm_runtime" in normalized:
            if (normalized["source_gemm_runtime"] != "vllm_0_30_torch_2_13_cu130_cublas13_1_1_fp16_unquantized"
                    or variant != "gemm" or compute_dtype != "fp16" or shape["b"] != 1
                    or output_dtype not in (None, "fp16") or normalized["beta"] != 0
                    or "mathematical_program" in normalized
                    or any(name in normalized for name in ("model_input_shape", "graph_runtime_mode"))):
                raise ValueError("observed FP16 GEMM runtime requires its homogeneous eager0.30 ordinary source")
        if variant == "gemm":
            if "source_marlin_w8a16" in normalized:
                required.update({"source_marlin_w8a16", "weight_dtype", "weight_group_size", "scale_dtype"})
                if (not required.issubset(normalized) or normalized["source_marlin_w8a16"] is not True
                        or "mathematical_program" in normalized or compute_dtype != "bf16" or output_dtype != "bf16"
                        or normalized["weight_dtype"] != "fp8" or normalized["weight_group_size"] != 32
                        or normalized["scale_dtype"] != "ue8m0" or shape["b"] != 1):
                    raise ValueError("Marlin W8A16 requires BF16 A/C and group32 UE8M0-scaled E4M3 B")
            optional.add("mathematical_program")
            if "mathematical_program" in normalized:
                program = normalized["mathematical_program"]
                if program == "unquantized_fp32_flops_bytes_v1":
                    if compute_dtype != "fp32" or output_dtype not in (None, "fp32") or shape["b"] != 1:
                        raise ValueError("unquantized FP32 mathematical GEMM requires FP32 A/B/C")
                elif program == "bf16_inplace_addmm_v1":
                    required.update(("output_row_stride", "output_column_offset"))
                    if (not required.issubset(normalized) or compute_dtype != "bf16"
                            or output_dtype not in (None, "bf16") or shape["b"] != 1 or normalized["beta"] != 1
                            or type(normalized["output_row_stride"]) is not int
                            or type(normalized["output_column_offset"]) is not int
                            or not 0 <= normalized["output_column_offset"] <= normalized["output_row_stride"] - shape["n"]):
                        raise ValueError("in-place BF16 addmm requires beta one and a valid output slice")
                elif program in UNQUANTIZED_16BIT_GEMM_DTYPES:
                    required.update({"weight_dtype", "weight_group_size", "has_bias"})
                    source_dtype = UNQUANTIZED_16BIT_GEMM_DTYPES[program]
                    if (not {"weight_dtype", "weight_group_size", "has_bias"}.issubset(normalized)
                            or compute_dtype != source_dtype or output_dtype not in (None, source_dtype) or shape["b"] != 1
                            or normalized["beta"] != 0
                            or normalized["weight_dtype"] != source_dtype
                            or type(normalized["weight_group_size"]) is not int or normalized["weight_group_size"] != 0
                            or normalized["has_bias"] is not False):
                        raise ValueError("unquantized 16-bit mathematical GEMM requires homogeneous A/B/C, beta zero, no bias and no weight quantization")
                elif program == "block_fp8_quantized_input_fp32_scales_v1":
                    required.update({"weight_dtype", "weight_group_size", "has_bias"})
                    if (not required.issubset(normalized) or compute_dtype != "fp8" or output_dtype != "bf16"
                            or shape["b"] != 1 or shape["k"] % 128 or shape["n"] % 128
                            or normalized["weight_dtype"] != "fp8" or normalized["weight_group_size"] != 128
                            or normalized["has_bias"] is not False):
                        raise ValueError("prequantized block-FP8 MM requires FP8 A/B, FP32 group128 scales and BF16 C")
                elif program == "packed_fp4_source_v1":
                    required.update({"weight_dtype", "weight_group_size", "has_bias",
                        "output_dtype", "compute_format", "weight_matrix_count",
                        "matrix_row_counts", "input_quantized"})
                    if not required.issubset(normalized):
                        raise ValueError("packed-FP4 source GEMM requires its complete operand program")
                    matrix_count = normalized["weight_matrix_count"]
                    rows = normalized["matrix_row_counts"]
                    if (compute_dtype not in ("bf16", "fp8", "fp32") or output_dtype not in ("bf16", "fp32")
                            or normalized["weight_dtype"] != "mxfp4"
                            or type(normalized["weight_group_size"]) is not int
                            or normalized["weight_group_size"] != 32
                            or normalized["has_bias"] is not False
                            or normalized["compute_format"] not in ("fp8", "fp4")
                            or type(matrix_count) is not int or matrix_count < 1
                            or not isinstance(rows, (tuple, list)) or len(rows) != matrix_count
                            or any(type(value) is not int or value < 1 for value in rows)
                            or sum(rows) != shape["b"] * shape["m"]
                            or shape["k"] % 32
                            or type(normalized["input_quantized"]) is not bool):
                        raise ValueError("packed-FP4 source GEMM requires conserved matrix rows, group32 weights and explicit compute format")
                    normalized["matrix_row_counts"] = tuple(rows)
                elif program in ("mxfp4_bf16_flops_bytes_v1", "mxfp4_fp8_flops_bytes_v1"):
                    required.update({"weight_dtype", "weight_group_size", "has_bias"})
                    expected_dtype = "fp8" if program == "mxfp4_fp8_flops_bytes_v1" else "bf16"
                    if (not required.issubset(normalized) or compute_dtype != expected_dtype
                            or output_dtype not in (("bf16",) if expected_dtype == "fp8" else (None, "bf16")) or shape["b"] != 1 or shape["k"] % 32
                            or normalized["weight_dtype"] != "mxfp4"
                            or type(normalized["weight_group_size"]) is not int
                            or normalized["weight_group_size"] != 32 or normalized["has_bias"] is not False
                            or (expected_dtype == "fp8" and shape["k"] % 128)):
                        raise ValueError("MXFP4 mathematical GEMM requires declared BF16/FP8 A, BF16 C, group32 E2M1 weights/E8M0 scales and no bias")
                elif program == "mxfp8_group32_ue8m0_v1":
                    required.update({"weight_group_size", "scale_dtype"})
                    if (not required.issubset(normalized) or compute_dtype != "bf16"
                            or output_dtype not in (None, "bf16") or shape["b"] < 1
                            or shape["k"] % 32 or normalized["weight_group_size"] != 32
                            or normalized["scale_dtype"] != "ue8m0"):
                        raise ValueError("MXFP8 mathematical GEMM requires BF16 output and group32 UE8M0 scales")
                elif (program != "block_fp8_fp32_scales_v1"
                        or compute_dtype != "bf16" or output_dtype not in (None, "bf16")
                        or shape["b"] != 1 or shape["k"] % 128):
                    raise ValueError("block-FP8 mathematical GEMM requires BF16 output and whole128 input groups")
                elif "input_quantized" in normalized:
                    optional.add("input_quantized")
                    if type(normalized["input_quantized"]) is not bool or normalized["beta"] != 0:
                        raise ValueError("block-FP8 linear requires boolean input_quantized and beta zero")
        if output_dtype is not None and (not isinstance(output_dtype, str) or output_dtype not in DTYPE_BYTES):
            raise ValueError("GEMM output_dtype must be a supported explicit dtype or None")
        quantized_mixed = ("mathematical_program" in normalized
            and normalized["mathematical_program"] in ("mxfp4_fp8_flops_bytes_v1", "block_fp8_quantized_input_fp32_scales_v1", "packed_fp4_source_v1"))
        if not quantized_mixed and output_dtype is not None and output_dtype != compute_dtype and (compute_dtype, output_dtype, variant) != ("bf16", "fp32", "gemm"):
            raise ValueError("mixed-output GEMM supports BF16 inputs and FP32 output only")
        if not quantized_mixed and output_dtype is not None and output_dtype != compute_dtype:
            optional.update({"weight_dtype", "weight_group_size"})
            if "weight_dtype" not in normalized:
                normalized["weight_dtype"] = "bf16"
            if "weight_group_size" not in normalized:
                normalized["weight_group_size"] = 0
            if (normalized["weight_dtype"] != "bf16"
                    or type(normalized["weight_group_size"]) is not int
                    or normalized["weight_group_size"] != 0):
                raise ValueError("mixed-output GEMM requires unquantized BF16 weights")
    if kind is KernelType.VECTOR and variant == "silu":
        optional.add("swiglu_limit")
        if "swiglu_limit" not in normalized:
            normalized["swiglu_limit"] = None
        limit = normalized["swiglu_limit"]
        if limit is not None and (isinstance(limit, bool)
                or not isinstance(limit, (int, float))
                or not math.isfinite(limit) or limit <= 0):
            raise ValueError("silu swiglu_limit must be finite positive or None")
    if "packed_weight_storage" in normalized:
        if (kind is not KernelType.VECTOR
                or variant not in ("gather", "vocab_parallel_embedding", "mhc_pre", "mhc_post_pre", "hc_head")
                or normalized["packed_weight_storage"] != "mxfp4_group32"
                or compute_dtype != "bf16" or "hidden" not in shape or shape["hidden"] % 32):
            raise ValueError("packed weight storage requires a supported BF16 vector source with complete group32 weight rows")
        optional.add("packed_weight_storage")
    if kind is KernelType.FUSED_MOE:
        if (normalized.get("routed_weight_dtype") == "mxfp4"
                and normalized.get("source_padding_routing") == "hash_topk_masked_ids_minus_one"):
            optional.update(("source_valid_tokens", "source_padding_routing"))
        else:
            optional.add("source_valid_tokens")
    missing = required - set(normalized)
    if missing:
        raise ValueError(
            f"{kind.value}/{variant} missing attributes: {sorted(missing)}")
    unknown = set(normalized) - required - optional
    if unknown:
        raise ValueError(
            f"unknown {kind.value}/{variant} attributes: {sorted(unknown)}")
    if "helper_launch" in normalized:
        # Helper/glue emission contract attribute: a workload-node may carry
        # exactly one emission class (docs/serving_system.md §11).  The value is a mapping with one non-empty "class" string; the
        # harness and lowering read it structurally, never by kernel name.
        helper = normalized["helper_launch"]
        if (not isinstance(helper, Mapping)
                or set(helper) != {"class"}
                or not isinstance(helper["class"], str)
                or not helper["class"].strip()):
            raise ValueError(
                f"{kind.value}/{variant} helper_launch must be a mapping "
                "with exactly one non-empty 'class' string")
    if (kind is KernelType.VECTOR
            and variant in ("elementwise", "elementwise_pytorch_vec4")
            and "input_materialization" in normalized):
        if normalized["input_materialization"] != (
                "grouped_strided_to_contiguous"):
            raise ValueError(
                "VECTOR copy input_materialization must be "
                "grouped_strided_to_contiguous")
        dimensions = {
            name: normalized[name]
            for name in NORM_INPUT_MATERIALIZATION_FIELDS[1:]
        }
        if any(isinstance(value, bool) or not isinstance(value, int)
               for value in dimensions.values()):
            raise TypeError(
                "VECTOR grouped input materialization dimensions must be "
                "integers")
        if any(value <= 0 for value in dimensions.values()):
            raise ValueError(
                "VECTOR grouped input materialization dimensions must be "
                "positive")
        copied_elements = (
            dimensions["input_outer_groups"]
            * dimensions["input_rows_per_group"]
            * dimensions["input_row_stride_elements"])
        if copied_elements != shape["element_count"]:
            raise ValueError(
                "VECTOR grouped input materialization dimensions disagree "
                "with element_count")
        if dimensions["input_group_stride_elements"] <= (
                dimensions["input_rows_per_group"]
                * dimensions["input_row_stride_elements"]):
            raise ValueError(
                "VECTOR grouped input materialization requires an "
                "inter-group gap")
    if (kind is KernelType.VECTOR
            and variant in ("rmsnorm", "add_rmsnorm")
            and "input_materialization" in normalized):
        if set(NORM_INPUT_MATERIALIZATION_FIELDS) - set(normalized):
            raise ValueError(
                "VECTOR Norm input materialization contract is incomplete")
        if normalized["input_materialization"] != "grouped_strided_to_contiguous":
            raise ValueError(
                "VECTOR Norm input_materialization must be grouped_strided_to_contiguous")
        dimensions = {
            name: normalized[name]
            for name in NORM_INPUT_MATERIALIZATION_FIELDS[1:]
        }
        if any(isinstance(value, bool) or not isinstance(value, int)
               for value in dimensions.values()):
            raise TypeError(
                "VECTOR Norm grouped input materialization dimensions must be integers")
        if any(value <= 0 for value in dimensions.values()):
            raise ValueError(
                "VECTOR Norm grouped input materialization dimensions must be positive")
        physical_rows = (normalized["model_input_shape"]["rows"]
            if "model_input_shape" in normalized else shape["rows"])
        if (dimensions["input_outer_groups"] * dimensions["input_rows_per_group"]
                != physical_rows):
            raise ValueError(
                "VECTOR Norm grouped input rows disagree with the normalized shape")
        if dimensions["input_row_stride_elements"] != shape["hidden"]:
            raise ValueError(
                "VECTOR Norm grouped input row stride must equal hidden width")
        if dimensions["input_group_stride_elements"] <= (
                dimensions["input_rows_per_group"] * shape["hidden"]):
            raise ValueError(
                "VECTOR Norm grouped input must contain a physical inter-group gap")
    if kind is KernelType.VECTOR and variant == "moe_swiglu":
        routed_rows = normalized["routed_rows"]
        if isinstance(routed_rows, bool) or not isinstance(routed_rows, int):
            raise TypeError("VECTOR/moe_swiglu routed_rows must be an integer")
        if routed_rows <= 0:
            raise ValueError("VECTOR/moe_swiglu routed_rows must be positive")
        if routed_rows > shape["tokens"] * shape["topk"]:
            raise ValueError(
                "VECTOR/moe_swiglu routed_rows cannot exceed tokens * topk")
    if (kind is KernelType.VECTOR
            and variant == "moe_compute_expert_tokens"):
        raw_counts = normalized["tokens_per_expert"]
        if (not isinstance(raw_counts, (list, tuple))
                or any(isinstance(value, bool) or not isinstance(value, int)
                       for value in raw_counts)):
            raise TypeError(
                "VECTOR/moe_compute_expert_tokens tokens_per_expert must "
                "contain integers")
        counts = tuple(raw_counts)
        if (len(counts) != shape["experts"]
                or any(value < 0 for value in counts)):
            raise ValueError(
                "VECTOR/moe_compute_expert_tokens tokens_per_expert must "
                "contain one non-negative count per expert")
        expected = shape["tokens"] * shape["topk"]
        if sum(counts) != expected:
            raise ValueError(
                "VECTOR/moe_compute_expert_tokens tokens_per_expert sum "
                f"{sum(counts)} != tokens*topk {expected}")
        normalized["tokens_per_expert"] = counts
    if kind is KernelType.FLASH_ATTN:
        if not isinstance(normalized["causal"], bool):
            raise ValueError("FLASH_ATTN causal must be boolean")
        if variant in ("prefill", "decode", "combine", "split_combine"):
            if "return_softmax_lse" in normalized:
                if (variant != "combine" or type(normalized["return_softmax_lse"]) is not bool
                        or shape["head_dim"] != 128 or shape["num_kv_heads"] != shape["num_query_heads"]
                        or (normalized["causal"] and tuple(normalized["q_lens"]) != tuple(normalized["kv_lens"]))
                        or normalized["kv_layout"] != "contiguous"
                        or normalized["fa_ksteps"] is not None or normalized["fa_eff_mfrac"] != 1.0
                        or any(name in normalized for name in ("graph_runtime_mode", "model_input_shape",
                            "model_input_q_lens", "model_input_kv_lens", "graph_logical_tokens", "graph_model_input_tokens"))):
                    raise ValueError("final split-prefill LSE requires its exact unpadded128-wide combine interface")
            if (isinstance(normalized["fa_eff_mfrac"], bool)
                    or not isinstance(
                        normalized["fa_eff_mfrac"], (int, float))):
                raise TypeError("FLASH_ATTN fa_eff_mfrac must be numeric")
            fraction = float(normalized["fa_eff_mfrac"])
            if not math.isfinite(fraction) or not 0 < fraction <= 1:
                raise ValueError("FLASH_ATTN fa_eff_mfrac must be in (0, 1]")
            normalized["fa_eff_mfrac"] = fraction
            if normalized["fa_ksteps"] is not None:
                if (isinstance(normalized["fa_ksteps"], bool)
                        or not isinstance(normalized["fa_ksteps"], int)):
                    raise TypeError("FLASH_ATTN fa_ksteps must be an integer")
                steps = normalized["fa_ksteps"]
                if steps <= 0:
                    raise ValueError("FLASH_ATTN fa_ksteps must be positive")
                normalized["fa_ksteps"] = steps
        elif variant in ("mla_prefill", "mla_decode", "mla_absorbed_prefill", "kimi_k3_nope_context_attention"):
            if "return_softmax_lse" in normalized:
                if (variant not in ("mla_prefill", "mla_absorbed_prefill", "kimi_k3_nope_context_attention")
                        or type(normalized["return_softmax_lse"]) is not bool
                        or (variant == "mla_absorbed_prefill" and "mathematical_program" not in normalized)):
                    raise ValueError("MLA return_softmax_lse requires a boolean prefill output contract")
                if "attention_backend" in normalized:
                    raise NotImplementedError("explicit MLA LSE output currently requires the FA3 analytical source path")
            if variant == "kimi_k3_nope_context_attention":
                if "context_start" in normalized:
                    start = normalized["context_start"]
                    if type(start) is not int or not 0 <= start < 2**31:
                        raise ValueError("K3 context attention requires a nonnegative INT32 chunk start")
                if "output_target" in normalized:
                    if normalized["output_target"] not in ("chunk_partial", "context_accumulator"):
                        raise ValueError("K3 context attention requires an explicit valid output target")
                    if (normalized["output_target"] == "context_accumulator"
                            and ("context_start" not in normalized or normalized["context_start"] != 0)):
                        raise ValueError("K3 continuation attention cannot overwrite its context accumulator")
                if (compute_dtype != "bf16" or normalized["causal"] is not False
                        or normalized["return_softmax_lse"] is not True
                        or normalized["full_cuda_graphs"] is not False
                        or normalized["max_cudagraph_capture_size"] != 0
                        or shape["batch"] != 1 or shape["num_query_heads"] != 96
                        or (shape["qk_head_dim"], shape["v_head_dim"], shape["kv_lora_rank"]) != (192, 128, 512)):
                    raise ValueError("K3 context attention requires exact BF16 TP1 noncausal output+FP32 LSE source geometry")
            if ("attention_backend" in normalized
                    and normalized["attention_backend"] != "flashinfer"):
                raise ValueError(
                    "MLA attention_backend must be 'flashinfer' when given")
            if normalized["kv_layout"] != "mla":
                raise ValueError("MLA attention requires kv_layout='mla'")
            if (normalized["kv_dist"] != "uniform"
                    and not (sparse_fa3 and normalized["kv_dist"] == "explicit")):
                raise ValueError("MLA attention requires uniform lengths or an explicit sparse FA3 source")
            if not isinstance(normalized["full_cuda_graphs"], bool):
                raise TypeError("MLA full_cuda_graphs must be boolean")
            capture = normalized["max_cudagraph_capture_size"]
            if (isinstance(capture, bool) or not isinstance(capture, int)
                    or capture < 0):
                raise ValueError(
                    "MLA max_cudagraph_capture_size must be a non-negative "
                    "integer (0 when CUDA graphs are disabled)")
            if normalized["full_cuda_graphs"] and capture == 0:
                raise ValueError(
                    "MLA full CUDA graphs require a positive capture size")
            graph_fields = {
                "graph_logical_tokens", "graph_model_input_tokens",
                "graph_runtime_mode"}
            present = graph_fields & set(normalized)
            if present:
                if present != graph_fields:
                    raise ValueError(
                        "MLA graph token domain must be complete: "
                        f"present={sorted(present)}")
                if variant != "mla_decode":
                    raise ValueError(
                        "only MLA decode carries a graph token domain")
                logical = normalized["graph_logical_tokens"]
                physical = normalized["graph_model_input_tokens"]
                if (any(isinstance(value, bool) or not isinstance(value, int)
                        or value <= 0 for value in (logical, physical))
                        or physical < logical):
                    raise ValueError(
                        "MLA graph token domain must be positive and "
                        "non-shrinking")
                if normalized["graph_runtime_mode"] != "FULL":
                    raise ValueError(
                        "MLA decode padding is a FULL CUDA-graph domain")
                if logical != sum(normalized["q_lens"]):
                    raise ValueError(
                        "MLA graph logical tokens disagree with q_lens")
        else:
            raise AssertionError(
                f"unhandled FLASH_ATTN variant: {variant!r}")
        # The expanded MLA combine describes the 128-wide output. It has
        # no QK width field, but inherits the main's independent KV extent.
        from .hardware_spec import HWSpec
        mla_context_combine = (
            variant == "combine" and compute_dtype == "bf16"
            and launch is not None and launch.algorithm == FA3_PREFILL_COMBINE_ALGORITHM
            and hardware_id is not None and HWSpec.source_contract_supported("vllm_fa3_mla_caller", hardware_id)
            and normalized["kv_layout"] == "contiguous" and normalized["kv_dist"] == "uniform"
            and shape["head_dim"] == 128 and shape["num_query_heads"] == shape["num_kv_heads"]
            and normalized["fa_ksteps"] is None and normalized["fa_eff_mfrac"] == 1.0
            and not {"source_program", "graph_runtime_mode", "model_input_shape",
                     "model_input_q_lens", "model_input_kv_lens"}.intersection(normalized)
            and launch.tiling is not None and type(launch.tiling.num_kv_splits) is int
            and 1 < launch.tiling.num_kv_splits <= 256)
        _normalize_request_lengths("FLASH_ATTN", normalized, shape, mla_context_combine=mla_context_combine)
        if (sparse_fa3 and normalized["kv_dist"] == "uniform"
                and len(set(normalized["kv_lens"])) != 1):
            raise ValueError("sparse FA3 uniform label requires equal live lengths")
        if variant == "mla_decode" and "mathematical_program" in normalized:
            if (compute_dtype != "bf16" or normalized["causal"] is not True
                    or shape["num_query_heads"] <= 0
                    or (shape["qk_head_dim"], shape["v_head_dim"], shape["kv_lora_rank"]) != (576, 512, 512)
                    or len(set(normalized["q_lens"])) != 1
                    or any(not 1 <= q <= 128 or (k < q
                        and normalized["mathematical_program"] != "bf16_mla_causal_empty_rows_softmax_v1")
                        for q, k in zip(normalized["q_lens"], normalized["kv_lens"], strict=True))
                    or normalized["full_cuda_graphs"] is not False or normalized["max_cudagraph_capture_size"] != 0
                    or any(name in normalized for name in ("graph_logical_tokens", "graph_model_input_tokens",
                        "graph_runtime_mode", "attention_backend"))):
                raise ValueError("MLA mathematical program requires BF16 unpadded uniform queries<=128 without a provider")
        if variant == "mla_absorbed_prefill" and "mathematical_program" in normalized:
            if "absorbed_query_source" in normalized:
                if (normalized["absorbed_query_source"] != "vllm_0_30_kimi_k3_flashattn_mla"
                        or max(normalized["q_lens"]) > 512
                        or any(q < 1 or q > k for q, k in zip(normalized["q_lens"], normalized["kv_lens"], strict=True))
                        or not 0 < shape["num_query_heads"] <= 96 or 96 % shape["num_query_heads"]):
                    raise ValueError("K3 absorbed prefill requires complete short queries and whole local heads")
            elif not 0 < sum(k - q for q, k in zip(normalized["q_lens"], normalized["kv_lens"], strict=True)) < 8192:
                raise ValueError("SGLang absorbed MLA prefill requires a declared prefix sum1..8191")
            if (compute_dtype != "bf16" or normalized["causal"] is not True
                    or (shape["qk_head_dim"], shape["v_head_dim"], shape["kv_lora_rank"]) != (576, 512, 512)
                    or "return_softmax_lse" not in normalized or normalized["return_softmax_lse"] is not False
                    or normalized["full_cuda_graphs"] is not False or normalized["max_cudagraph_capture_size"] != 0
                    or any(name in normalized for name in ("graph_logical_tokens", "graph_model_input_tokens",
                        "graph_runtime_mode", "attention_backend"))):
                raise ValueError("absorbed MLA prefill math requires BF16 causal no-LSE and no provider/graph")
        if variant == "mla_prefill" and "mathematical_program" in normalized:
            context_program = normalized["mathematical_program"] in (
                "bf16_mla_context_softmax_v1", "bf16_mla_context_empty_rows_softmax_v1")
            if (normalized["mathematical_program"] == "bf16_mla_context_empty_rows_softmax_v1"
                    and ((shape["qk_head_dim"], shape["v_head_dim"], shape["kv_lora_rank"]) != (192, 128, 512)
                        or not any(k == 0 for k in normalized["kv_lens"]))):
                raise ValueError("empty-row MLA context requires V3 geometry and at least one declared zero-KV request")
            one_shot = normalized["mathematical_program"] == "bf16_mla_one_shot_prefill_softmax_v1"
            if one_shot and (type(normalized["prefix_cache_threshold"]) is not int or normalized["prefix_cache_threshold"] != 8192
                    or type(normalized["max_kv_chunk_capacity"]) is not int or normalized["max_kv_chunk_capacity"] <= 0
                    or not 8192 <= sum(k - q for q, k in zip(normalized["q_lens"], normalized["kv_lens"]))
                    or sum(normalized["kv_lens"]) > normalized["max_kv_chunk_capacity"]
                    or normalized["return_softmax_lse"] is not False
                    or (shape["qk_head_dim"], shape["v_head_dim"], shape["kv_lora_rank"]) != (192, 128, 512)):
                raise ValueError("MLA one-shot math requires the declared8192 prefix threshold, chunk capacity and no-LSE V3 geometry")
            if (compute_dtype != "bf16" or normalized["causal"] is not (not context_program)
                    or (shape["qk_head_dim"], shape["v_head_dim"], shape["kv_lora_rank"]) not in ((192, 128, 512), (256, 256, 512))
                    or (not context_program and not one_shot and normalized["q_lens"] != normalized["kv_lens"])
                    or normalized["full_cuda_graphs"] is not False or normalized["max_cudagraph_capture_size"] != 0
                    or "return_softmax_lse" not in normalized
                    or type(normalized["return_softmax_lse"]) is not bool
                    or (context_program and not normalized["return_softmax_lse"])
                    or any(name in normalized for name in ("graph_logical_tokens", "graph_model_input_tokens",
                        "graph_runtime_mode", "attention_backend"))):
                raise ValueError("MLA mathematical prefill requires its BF16 fresh/context lengths and LSE contract without a provider")
    elif kind in (KernelType.FUSED_MOE, KernelType.UNFUSED_MOE):
        counts = _expert_counts(normalized["tokens_per_expert"], "tokens_per_expert", shape["experts"])
        routed_tokens = shape["tokens"]
        if kind is KernelType.FUSED_MOE and "source_valid_tokens" in normalized:
            routed_tokens = normalized["source_valid_tokens"]
            v4_hash = (normalized.get("routed_weight_dtype") == "mxfp4"
                and normalized.get("source_padding_routing") == "hash_topk_masked_ids_minus_one")
            if v4_hash:
                if (type(routed_tokens) is not int or not 0 < routed_tokens <= shape["tokens"]
                        or any(value > routed_tokens for value in counts)):
                    raise ValueError("V4 hash expert assignments require a proven masked padding domain")
            elif (type(routed_tokens) is not int or not 0 < routed_tokens < shape["tokens"]
                    or normalized["expert_parallel_size"] != 2 or any(value > routed_tokens for value in counts)):
                raise ValueError("masked expert assignments require live EP2 rows and trailing padding")
        expected = routed_tokens * shape["topk"]
        if sum(counts) != expected:
            raise ValueError(
                f"tokens_per_expert sum {sum(counts)} != tokens*topk "
                f"{expected}")
        normalized["tokens_per_expert"] = counts
        if kind is KernelType.FUSED_MOE:
            ep_size = normalized["expert_parallel_size"]
            expert_rank = normalized["expert_rank"]
            if (isinstance(ep_size, bool)
                    or not isinstance(ep_size, int)):
                raise TypeError("expert_parallel_size must be an integer")
            if ep_size <= 0:
                raise ValueError(
                    "expert_parallel_size must be positive")
            if (isinstance(expert_rank, bool)
                    or not isinstance(expert_rank, int)):
                raise TypeError("expert_rank must be an integer")
            if not 0 <= expert_rank < ep_size:
                raise ValueError(
                    "expert_rank must be within expert_parallel_size")

            owned = _expert_integers(normalized["owned_experts"], "owned_experts")
            expected_owned = linear_expert_partition(shape["experts"], ep_size, expert_rank)
            if owned != expected_owned:
                raise ValueError(
                    "owned_experts disagrees with the canonical contiguous "
                    "expert-parallel placement")
            normalized["owned_experts"] = owned

            local_counts = _expert_counts(normalized["local_tokens_per_expert"],
                "local_tokens_per_expert", shape["experts"])
            # Contiguity was checked above. Slice the owned range once
            # instead of scanning the partition for every global expert.
            first = expected_owned[0] if expected_owned else 0
            stop = first + len(expected_owned)
            expected_local_counts = (0,) * first + counts[first:stop] + (0,) * (len(counts) - stop)
            if local_counts != expected_local_counts:
                raise ValueError(
                    "local_tokens_per_expert disagrees with global routing "
                    "and owned_experts")
            normalized["local_tokens_per_expert"] = local_counts
            normalized["expert_parallel_size"] = ep_size
            normalized["expert_rank"] = expert_rank
        elif kind is KernelType.UNFUSED_MOE:
            local_counts = counts
            owned = tuple(range(shape["experts"]))
        else:
            raise AssertionError(f"unexpected MoE kernel kind: {kind!r}")
        windows = normalized["expert_weight_tile_rows"]
        if windows is not None:
            if (not isinstance(windows, (list, tuple))
                    or any(isinstance(value, bool)
                           or not isinstance(value, (int, float))
                           for value in windows)):
                raise TypeError(
                    "expert_weight_tile_rows must contain numeric values")
            windows = tuple(float(value) for value in windows)
            if len(windows) != shape["experts"]:
                raise ValueError(
                    "expert_weight_tile_rows must contain one value per expert")
            invalid_windows = [
                (count, window)
                for count, window in zip(local_counts, windows)
                if (not math.isfinite(window) or window < 0
                    or (count > 0 and window <= 0))
            ]
            if invalid_windows:
                raise ValueError(
                    "expert_weight_tile_rows must be finite and non-negative, "
                    "and positive for every active expert")
            if (kind is KernelType.FUSED_MOE
                    and any(windows[expert_id] != 0.0
                            for expert_id in range(shape["experts"])
                            if expert_id not in owned)):
                raise ValueError(
                    "expert_weight_tile_rows must be zero for non-owned "
                    "experts")
            normalized["expert_weight_tile_rows"] = windows
        if kind is KernelType.FUSED_MOE and "routed_weight_dtype" in normalized:
            routed_dtype = normalized["routed_weight_dtype"]
            if routed_dtype not in ("bf16", "fp8", "int4", "mxfp4"):
                raise ValueError(
                    "FUSED_MOE routed_weight_dtype must be bf16, fp8, int4 "
                    "or mxfp4")
            group_size = normalized["weight_group_size"]
            if isinstance(group_size, bool) or not isinstance(group_size, int):
                raise TypeError("FUSED_MOE weight_group_size must be an integer")
            if ((routed_dtype in ("bf16", "fp8") and group_size != 0)
                    or (routed_dtype == "int4" and group_size <= 0)
                    or (routed_dtype == "mxfp4" and group_size != 32)):
                raise ValueError(
                    "FUSED_MOE weight_group_size disagrees with routed weight "
                    "dtype")
            if "fused_shared_experts" in normalized:
                fused = normalized["fused_shared_experts"]
                if isinstance(fused, bool) or fused != 1:
                    raise ValueError(
                        "FUSED_MOE fused_shared_experts must be 1 (one "
                        "shared expert fused into the routed kernel)")
                if routed_dtype != "fp8":
                    raise ValueError(
                        "FUSED_MOE fused shared experts are source-backed "
                        "only for the FP8 block kernel")
            scaling = normalized["routed_scaling_factor"]
            if (isinstance(scaling, bool)
                    or not isinstance(scaling, (int, float))
                    or not math.isfinite(scaling)
                    or scaling <= 0):
                raise ValueError(
                    "FUSED_MOE routed_scaling_factor must be finite and "
                    "positive")
            normalized["routed_scaling_factor"] = float(scaling)
    elif kind is KernelType.GEMM and variant == "kimi_k3_nope_bmm":
        position = normalized["source_position"]
        if position not in ("W_UK_T", "W_UV"):
            raise ValueError("K3 NoPE BMM requires an explicit absorption or value projection source")
        expected = (96, 512, 128) if position == "W_UK_T" else (96, 128, 512)
        if (shape["b"], shape["n"], shape["k"]) != expected or shape["m"] <= 0:
            raise ValueError("K3 NoPE BMM requires exact BF16 TP1 checkpoint geometry")
    elif kind is KernelType.GEMM and variant == "batched_gemm":
        layout = normalized["batch_layout"]
        if layout not in ("strided", "einsum_bhr_hdr_bhd"):
            raise ValueError("GEMM/batched_gemm has an unsupported batch layout")
        if (layout == "einsum_bhr_hdr_bhd") != (normalized["weight_dtype"] == "fp8"):
            raise ValueError("FP8 batched GEMM requires the source einsum_bhr_hdr_bhd layout; BF16 requires strided")
        expected_strides = {
            "a_batch_stride_elements": shape["m"] * shape["k"],
            "b_batch_stride_elements": shape["k"] * shape["n"],
            # Source C is z[T,G,R], not a dense [G,T,R] allocation.
            # The group stride is R; the token stride is G*R.
            "c_batch_stride_elements": shape["n"] if layout == "einsum_bhr_hdr_bhd" else shape["m"] * shape["n"],
        }
        if "bmm_operand_views" in normalized:
            if layout != "strided" or compute_dtype != "bf16" or normalized["weight_dtype"] != "bf16":
                raise ValueError("BMM source views require homogeneous BF16 strided operands")
            b, m, n, k = (shape[axis] for axis in ("b", "m", "n", "k"))
            views = validate_bf16_bmm_views(normalized["bmm_operand_views"], b, m, n, k)
            normalized["bmm_operand_views"] = views
            expected_strides = {role + "_batch_stride_elements": view[0] // 2
                for role, view in zip(("a", "b", "c"), views, strict=True)}
        for name, expected in expected_strides.items():
            value = normalized[name]
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"GEMM/batched_gemm {name} must be an integer")
            if value != expected:
                raise ValueError(
                    f"GEMM/batched_gemm {name} must equal {expected}, got "
                    f"{value}")
        if normalized["weight_dtype"] == "bf16":
            if normalized["weight_group_size"] != 0:
                raise ValueError(
                    "GEMM/batched_gemm BF16 weights are unquantized "
                    "(weight_group_size 0)")
        elif normalized["weight_dtype"] == "fp8":
            expected_group = (32 if "mathematical_program" in normalized
                and normalized["mathematical_program"] == "mxfp8_group32_ue8m0_v1" else 128)
            if normalized["weight_group_size"] != expected_group:
                raise ValueError(
                    f"GEMM/batched_gemm FP8 weights require group {expected_group} scales")
        else:
            raise ValueError(
                "GEMM/batched_gemm requires BF16 or block-scaled FP8 "
                f"weights, got {normalized['weight_dtype']!r}")
    elif kind is KernelType.GEMM and variant == "moe_router":
        # DeepSeek-V3 routes with sigmoid scores; DeepSeek-V4 uses the
        # sqrtsoftplus scoring of its GateLinear (deepseek_v4 MoE gate).
        if normalized["score_function"] not in ("sigmoid", "sqrtsoftplus"):
            raise ValueError(
                "GEMM/moe_router requires sigmoid or sqrtsoftplus scoring")
        if normalized["topk_method"] != "noaux_tc":
            raise ValueError("GEMM/moe_router requires noaux_tc top-k")
        for name in ("expert_group_count", "topk_group_count"):
            value = normalized[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"GEMM/moe_router {name} must be positive")
        if normalized["topk_group_count"] > normalized["expert_group_count"]:
            raise ValueError(
                "GEMM/moe_router top-k groups cannot exceed expert groups")
        if not isinstance(normalized["normalize_topk_probability"], bool):
            raise TypeError(
                "GEMM/moe_router normalize_topk_probability must be boolean")
        if (normalized["weight_dtype"] != "bf16"
                or normalized["weight_group_size"] != 0):
            raise ValueError("GEMM/moe_router requires unquantized BF16 weights")
    elif kind is KernelType.SPARSE_ATTN_INDEXER:
        if variant == "dsa_index_reuse":
            if normalized["reuse_semantics"] != "alias":
                raise ValueError(
                    "SPARSE_ATTN_INDEXER reuse requires alias semantics")
        elif variant in (
                "dsa_indexer_prefill", "dsa_indexer_decode",
                "dsa_indexer_mixed", "dsv4_indexer_prefill",
                "dsv4_indexer_decode"):
            if normalized["causal"] is not True:
                raise ValueError("DSA indexer requires causal=True")
            if normalized["score_accumulator_dtype"] != "fp32":
                raise ValueError("DSA indexer requires FP32 score accumulation")
            if normalized["score_function"] != "weighted_dot_product_topk":
                raise ValueError(
                    "DSA indexer requires weighted_dot_product_topk scoring")
            if normalized["cache_layout"] != "paged_mla_indexer":
                raise ValueError("DSA indexer cache layout is invalid")
            if normalized["cache_quantization"] != (
                    "fp8_e4m3_with_ue8m0_scale"):
                raise ValueError("DSA indexer cache quantization is invalid")
            phases = tuple(normalized["request_phases"])
            if (len(phases) != shape["batch"]
                    or any(phase not in ("prefill", "decode")
                           for phase in phases)):
                raise ValueError(
                    "DSA indexer request_phases must contain one valid phase "
                    f"per request: variant={variant!r} batch={shape['batch']} "
                    f"phases={phases!r}")
            expected_phases = {
                "dsa_indexer_prefill": {"prefill"},
                "dsa_indexer_decode": {"decode"},
                "dsa_indexer_mixed": {"prefill", "decode"},
                "dsv4_indexer_prefill": {"prefill"},
                "dsv4_indexer_decode": {"decode"},
            }[variant]
            if set(phases) != expected_phases:
                raise ValueError(
                    f"{variant} request phases disagree with its variant")
            normalized["request_phases"] = phases
            _normalize_request_lengths(
                "SPARSE_ATTN_INDEXER", normalized, shape)
            # The phase split carries no q_len constraint: the decode group
            # absorbs plain single-token decodes and MTP/EAGLE verify windows
            # (q_len > 1 through the absorbed decode path), while the prefill
            # group covers chunked-prefill rows and single-token prefill tail
            # chunks.  Per-request q_lens <= kv_lens is already enforced by
            # _normalize_request_lengths.
        else:
            raise AssertionError(
                f"unhandled SPARSE_ATTN_INDEXER variant: {variant!r}")
        for name in ("topk_capacity",):
            value = normalized[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"SPARSE_ATTN_INDEXER {name} must be positive")
        if normalized["topk_index_dtype"] != "int32":
            raise ValueError("DSA top-k index dtype must be int32")
        if variant != "dsa_index_reuse" and normalized["topk_sentinel"] != -1:
            raise ValueError("DSA indexer top-k sentinel must be -1")
        if variant in ("dsa_indexer_prefill", "dsa_indexer_decode", "dsa_indexer_mixed"):
            program = normalized["mathematical_program"]
            cp, skip_clear = normalized["context_parallel_size"], normalized["skip_topk_buffer_clear"]
            spec_decode = program == "dsa_weighted_relu_specdecode_v1"
            if spec_decode and (type(normalized["num_speculative_tokens"]) is not int or normalized["num_speculative_tokens"] < 1
                    or type(normalized["decode_threshold"]) is not int
                    or normalized["decode_threshold"] != normalized["num_speculative_tokens"] + 1
                    or not any(phase == "decode" and q > 1 for phase, q in zip(normalized["request_phases"], normalized["q_lens"]))
                    or len({q for phase, q in zip(normalized["request_phases"], normalized["q_lens"]) if phase == "decode"}) != 1
                    or any((phase == "decode") != (q <= normalized["decode_threshold"])
                        for phase, q in zip(normalized["request_phases"], normalized["q_lens"]))):
                raise ValueError("DSA specdecode indexer requires its explicit positive depth+1 phase threshold")
            if program is None:
                if cp is not None or skip_clear is not None:
                    raise ValueError("DSA mathematical source fields require an explicit program")
            elif (type(cp) is not int or cp != 1 or type(skip_clear) is not bool or shape["head_dim"] != 128
                    or any(phase == "decode" and q != 1 and not spec_decode
                        for phase, q in zip(normalized["request_phases"], normalized["q_lens"], strict=True))
                    or not (spec_decode or (program == "dsa_weighted_relu_topk_v1" and variant == "dsa_indexer_decode"
                            and all(q == 1 for q in normalized["q_lens"]))
                        or (program == "dsa_weighted_relu_force_mqa_v1"
                            and variant in ("dsa_indexer_prefill", "dsa_indexer_mixed"))
                        or (program == "dsa_weighted_relu_dense_mha_v1" and variant in ("dsa_indexer_prefill", "dsa_indexer_mixed")
                            and "prefill" in normalized["request_phases"]
                            and all(q == kv and kv <= normalized["topk_capacity"]
                                for q, kv, phase in zip(normalized["q_lens"], normalized["kv_lens"],
                                    normalized["request_phases"], strict=True) if phase == "prefill")))):
                raise ValueError("DSA mathematical indexer requires its declared CP1 FP8 program and unpadded single-token decode rows")
        if variant in ("dsv4_indexer_prefill", "dsv4_indexer_decode"):
            cp = normalized["context_parallel_size"]
            if cp is not None and (type(cp) is not int or cp != 1):
                raise ValueError("V4 indexer source context_parallel_size must be explicitly CP1 or unknown")
            if cp == 1 and shape["head_dim"] != 128:
                raise ValueError("V4 CP1 indexer source requires 128-wide FP8 keys and one FP32 scale")
            if "v41_prefill_chunk" in normalized:
                if variant != "dsv4_indexer_prefill" or "v41_logits_width" not in normalized:
                    raise ValueError("V4.1 prefill chunk requires its score or selection stage")
                v41_prefill_skip_gather(shape, normalized)
            if "v41_prefill_max_model_len" in normalized:
                if (variant != "dsv4_indexer_prefill" or cp != 1 or shape["num_query_heads"] != 32
                        or "v41_indexer_stage" in normalized or "source_indexer_inputs" in normalized):
                    raise ValueError("V4.1 chunk bounds require logical CP1 prefill without native stage claims")
                v41_prefill_chunks(normalized["q_lens"], normalized["kv_lens"], shape["compress_ratio"],
                    normalized["v41_prefill_max_model_len"])
            # The V4 indexer scores one FP8 key per compressed state; with
            # the short-context fast path every candidate is selected, so
            # topk saturates at the compressed candidate count
            # (deepseek_v4/attention.py DeepseekV4Indexer).
            candidate_count = shape["kv_len"] // shape["compress_ratio"]
            if "candidate_mode" in normalized:
                width = normalized["candidate_width"]
                prefill = variant == "dsv4_indexer_prefill"
                packed_width = sum(kv // shape["compress_ratio"] for kv in normalized["kv_lens"])
                if (cp != 1 or shape["compress_ratio"] not in (1, 2) or shape["num_query_heads"] != 32
                        or type(width) is not int or (width != packed_width if prefill else
                            shape["q_len"] != 1 or width < max(1, candidate_count))
                        or normalized["candidate_mode"] not in ("write", "mask")
                        or type(normalized["candidate_output_columns"]) is not int
                        or normalized["candidate_output_columns"] != 2048
                        or "v41_indexer_stage" in normalized or "source_indexer_inputs" in normalized):
                    raise ValueError("V4.1 candidate work requires its CP1 C1/C2 32-head packed prefill or decode logits view")
            if shape["topk"] != min(
                    normalized["topk_capacity"], candidate_count):
                raise ValueError(
                    "DSV4 indexer topk must equal min(topk_capacity, "
                    "compressed candidate count)")
        elif (variant != "dsa_index_reuse"
                and shape["topk"] != min(
                    normalized["topk_capacity"], shape["kv_len"])):
            raise ValueError(
                "DSA indexer topk must equal min(topk_capacity, kv_len)")
    elif kind is KernelType.SPARSE_ATTN:
        dspark = ("mathematical_program" in normalized and normalized["mathematical_program"]
            == "vllm_0_30_dspark_swa_noncausal_softmax_v1")
        if dspark:
            if (normalized["causal"] is not False
                    or type(normalized["num_speculative_tokens"]) is not int
                    or normalized["num_speculative_tokens"] != 5
                    or any(type(q) is not int or q != 5 for q in normalized["q_lens"])):
                raise ValueError("DSpark sparse math requires its explicit noncausal anchor-plus-four-noise block")
        elif normalized["causal"] is not True:
            raise ValueError("SPARSE_ATTN requires causal=True")
        if normalized["indexer_type"] not in ("full", "shared"):
            raise ValueError("SPARSE_ATTN indexer_type must be full or shared")
        if normalized["kv_layout"] != "mla":
            raise ValueError("SPARSE_ATTN requires kv_layout='mla'")
        if normalized["kv_dist"] != "uniform":
            raise ValueError("SPARSE_ATTN requires kv_dist='uniform'")
        if normalized["topk_index_dtype"] != "int32":
            raise ValueError("SPARSE_ATTN top-k indices must be int32")
        _normalize_request_lengths("SPARSE_ATTN", normalized, shape)
        if variant == "dsa_sparse_decode" and "mathematical_program" in normalized:
            program = normalized["mathematical_program"]
            if program == "bf16_latent_specdecode_v1":
                if (type(normalized["num_speculative_tokens"]) is not int or normalized["num_speculative_tokens"] < 1
                        or type(normalized["decode_threshold"]) is not int
                        or normalized["decode_threshold"] != normalized["num_speculative_tokens"] + 1
                        or not 1 < shape["q_len"] <= normalized["decode_threshold"]):
                    raise ValueError("DSA specdecode attention requires queries within its positive depth+1 threshold")
                # vLLM 0.30 _forward_fp8_kv_mixed_batch passes q.unsqueeze(0)
                # and remaps each token in the caller. Native batched decode
                # and index-group reuse still require a rectangular batch.
                if len(set(normalized["q_lens"])) != 1 and not (
                        "packed_sparse_program" in normalized
                        and normalized["packed_sparse_program"] == "sm90_fp8_flattened"
                        and normalized["packed_sparse_remap"] == "vllm_index_remap_caller"):
                    raise ValueError("DSA specdecode attention requires uniform rows outside flattened FP8 caller remap")
            if program == "bf16_latent_reused_topk_v1":
                old = normalized["reused_selection_kv_lens"]
                if (normalized["indexer_type"] != "shared" or any(q != 1 for q in normalized["q_lens"])
                        or not isinstance(old, (tuple, list)) or len(old) != shape["batch"]
                        or any(type(k) is not int or not 0 < k <= current for k, current in zip(old, normalized["kv_lens"]))):
                    raise ValueError("DSA reused selection requires shared q1 and explicit prior causal KV lengths")
                normalized["reused_selection_kv_lens"] = tuple(old)
        selected = tuple(normalized["selected_kv_lens"])
        dsv4_variant = variant in ("dsv4_sparse_prefill", "dsv4_sparse_decode")
        if dsv4_variant:
            ratio = shape["compress_ratio"]
            selection = normalized["compressed_selection"]
            if selection not in ("candidate_upper_bound", "all_completed_states", "declared_causal_topk"):
                raise ValueError("invalid DSV4 compressed_selection")
            if selection == "declared_causal_topk" and ratio not in (1, 2, 4):
                raise ValueError("declared causal top-k cardinality requires C1/C2/C4")
            if selection == "all_completed_states" and ratio not in (1, 2, 4, 128):
                raise ValueError("DSV4 completed-state selection requires C1/C2/C4/C128")
            has_compressed = (normalized["compressed_tier"] if "compressed_tier" in normalized else ratio > 1)
            if not has_compressed:
                dsv4_expected = (0,) * shape["batch"]
            elif ratio in (1, 2):
                capacity = normalized["topk_capacity"]
                dsv4_expected = tuple(min(capacity, kv_len // ratio)
                    for kv_len in normalized["kv_lens"])
            elif ratio == 4:
                capacity = normalized["topk_capacity"]
                if (isinstance(capacity, bool)
                        or not isinstance(capacity, int) or capacity <= 0):
                    raise ValueError(
                        "SPARSE_ATTN topk_capacity must be positive and "
                        "cover topk")
                if selection == "all_completed_states" and max(normalized["kv_lens"]) // ratio > capacity:
                    raise ValueError("DSV4 all-completed selection exceeds short-context threshold")
                # Only completed C4 states exist: combine_topk_swa_indices
                # uses min((pos+1)//4, TOP_K), including the scored path.
                # Unknown IDs do not turn a partial compression window into
                # another valid candidate.
                dsv4_expected = tuple(
                    min(capacity, kv_len // ratio)
                    for kv_len in normalized["kv_lens"])
            elif ratio == 128:
                capacity = normalized["topk_capacity"]
                # C128 attends the FULL compressed range; there is no
                # indexer and no index_topk cap.  The selection count is
                # floor((position+1)/128) (deepseek_v4/sparse_mla.py:404
                # num_compressed; prefill gathers seq_lens//128,
                # flashmla.py _forward_prefill dequantize_and_gather), held
                # in a 128-aligned buffer (sparse_mla.py:39
                # _C128A_TOPK_ALIGNMENT, :155-170 c128a_max_compressed).
                if (isinstance(capacity, bool)
                        or not isinstance(capacity, int) or capacity <= 0
                        or capacity % 128):
                    raise ValueError(
                        "DSV4 C128 topk_capacity must be a positive "
                        "multiple of the 128-wide C128A topk buffer "
                        "alignment")
                dsv4_expected = tuple(
                    min(capacity, kv_len // ratio)
                    for kv_len in normalized["kv_lens"])
            else:
                raise ValueError(
                    f"DSV4 compress_ratio must be one of 1, 2, 4, 128, got "
                    f"{ratio}")
        else:
            dsv4_expected = None
        if (len(selected) != shape["batch"]
                or any(isinstance(value, bool) or not isinstance(value, int)
                       or value <= 0 for value in selected)):
            # DSV4 layers with no compressed state to attend (SWA-only
            # layers, or C128 sequences shorter than one compression window)
            # pass an empty selection upstream (flashmla.py forward_mqa;
            # sparse_mla.py:404 num_compressed == 0).
            if not (dsv4_variant
                    and len(selected) == shape["batch"]
                    and all(isinstance(value, int)
                            and not isinstance(value, bool) and value >= 0
                            for value in selected)):
                raise ValueError(
                    "SPARSE_ATTN selected_kv_lens must contain one positive "
                    "integer per request")
        if max(selected) != shape["topk"]:
            raise ValueError(
                "SPARSE_ATTN selected_kv_lens maximum disagrees with topk")
        normalized["selected_kv_lens"] = selected
        capacity = normalized["topk_capacity"]
        if (isinstance(capacity, bool) or not isinstance(capacity, int)
                or capacity <= 0 or shape["topk"] > capacity):
            raise ValueError(
                "SPARSE_ATTN topk_capacity must be positive and cover topk")
        expected_selected = tuple(
            min(capacity, kv_len) for kv_len in normalized["kv_lens"])
        if "reused_selection_kv_lens" in normalized:
            expected_selected = tuple(min(capacity, length) for length in normalized["reused_selection_kv_lens"])
        if dsv4_expected is not None:
            expected_selected = dsv4_expected
        if variant in ("dsv4_sparse_prefill", "dsv4_sparse_decode"):
            if shape["qk_head_dim"] != 512 or shape["v_head_dim"] != 512:
                raise ValueError(
                    "DSV4 sparse QK/V head dimensions must be 512 including RoPE")
            if (shape["compressed_state_bytes"] not in (528, 584)
                    or shape["swa_token_bytes"] != shape["compressed_state_bytes"]):
                raise ValueError(
                    "DSV4 compressed/SWA record storage must use the same 528 or 584 bytes; "
                    "K/V roles do not duplicate the stored row")
            # DeepSeek-V4 attends the selected compressed states (C4:
            # indexer top-k; C128: the full compressed range) alongside the
            # SWA window from the separate full-resolution cache
            # (deepseek_v4/nvidia/flashmla.py).
            swa = tuple(normalized["swa_kv_lens"])
            expected_swa = (tuple(q + min(shape["window_size"], kv - q)
                for q, kv in zip(normalized["q_lens"], normalized["kv_lens"], strict=True)) if dspark else tuple(
                min(shape["window_size"], kv_len)
                for kv_len in normalized["kv_lens"]))
            if (len(swa) != shape["batch"]
                    or any(isinstance(value, bool)
                           or not isinstance(value, int)
                           or value <= 0 for value in swa)
                    or swa != expected_swa):
                raise ValueError(
                    "DSpark SWA lengths must include the trailing context window and complete noncausal block"
                    if dspark else "DSV4 SPARSE_ATTN swa_kv_lens must equal min(window_size, kv_len) per request")
            normalized["swa_kv_lens"] = swa
        if variant == "dsv4_sparse_decode" and "mathematical_program" in normalized:
            if normalized["split_counts"] is not None:
                raise ValueError("mathematical sparse decode cannot claim native split counts")
        elif variant == "dsv4_sparse_decode":
            splits = tuple(normalized["split_counts"])
            if (len(splits) != shape["batch"]
                    or any(isinstance(value, bool)
                           or not isinstance(value, int) or value <= 0
                           for value in splits)):
                raise ValueError(
                    "DSV4 sparse decode split_counts must contain one "
                    "positive split count per request")
            normalized["split_counts"] = splits
        if selected != expected_selected:
            raise ValueError(
                "SPARSE_ATTN selected_kv_lens disagree with KV lengths and "
                "top-k capacity")
    elif kind is KernelType.KV_CACHE:
        if variant in ("mla_kv_cache", "dsa_fp8_index_cache"):
            all_pad = normalized["cache_write_semantics"] == "all_PAD_no_store"
            if all_pad:
                if ("source_dummy_run" not in normalized or normalized["source_dummy_run"] is not True
                        or "cache_write_valid_rows" not in normalized
                        or type(normalized["cache_write_valid_rows"]) is not int
                        or normalized["cache_write_valid_rows"] != 0
                        or variant == "mla_kv_cache" and ("mla_append_source" not in normalized
                            or normalized["mla_append_source"] != "k31_bf16_aligned_512_64_valid_slots")
                        or variant == "dsa_fp8_index_cache" and "fused_index_key_norm" not in normalized):
                    raise ValueError("all-PAD cache writes require a proved dummy source with zero valid rows")
            elif (normalized["cache_write_semantics"] != "append"
                    or "source_dummy_run" in normalized or "cache_write_valid_rows" in normalized):
                raise ValueError("KV_CACHE requires append without dummy flags or explicit all-PAD no-store semantics")
        if variant == "paged_kv_cache":
            layout = normalized["cache_layout"]
            if not isinstance(layout, str) or not layout.strip():
                raise TypeError(
                    "KV_CACHE/paged_kv_cache cache_layout must be a "
                    "non-empty string")
            if layout.strip().lower() != "paged":
                raise NotImplementedError(
                    "KV_CACHE/paged_kv_cache supports only paged "
                    "layout")
            normalized["cache_layout"] = "paged"
            head_layout = normalized["cache_head_layout"]
            if not isinstance(head_layout, str) or not head_layout.strip():
                raise TypeError(
                    "KV_CACHE/paged_kv_cache cache_head_layout must "
                    "be a non-empty string")
            head_layout = head_layout.strip().lower()
            if head_layout not in ("hnd", "nhd"):
                raise NotImplementedError(
                    "KV_CACHE/paged_kv_cache requires hnd or nhd "
                    "head layout")
            normalized["cache_head_layout"] = head_layout
            kv_cache_dtype = normalized["kv_cache_dtype"]
            if (not isinstance(kv_cache_dtype, str)
                    or not kv_cache_dtype.strip()):
                raise TypeError(
                    "KV_CACHE/paged_kv_cache kv_cache_dtype must be "
                    "a non-empty string")
            if kv_cache_dtype.strip().lower() != "auto":
                raise NotImplementedError(
                    "KV_CACHE/paged_kv_cache currently requires "
                    "kv_cache_dtype='auto'")
            normalized["kv_cache_dtype"] = "auto"
            for name in (
                    "cache_storage_matches_input", "slot_mapping_all_valid"):
                if not isinstance(normalized[name], bool):
                    raise TypeError(
                        f"KV_CACHE/paged_kv_cache {name} must be "
                        "boolean")
                if not normalized[name] and (name != "slot_mapping_all_valid" or "valid_token_count" not in normalized):
                    raise NotImplementedError(
                        f"KV_CACHE/paged_kv_cache requires "
                        f"{name}=True")
            alignment = normalized["vector_copy_base_alignment_bytes"]
            if (isinstance(alignment, bool)
                    or not isinstance(alignment, int)):
                raise TypeError(
                    "KV_CACHE/paged_kv_cache alignment must be an "
                    "integer")
            if alignment <= 0 or alignment & (alignment - 1):
                raise ValueError(
                    "KV_CACHE/paged_kv_cache alignment must be a "
                    "positive power of two")
            expected_elements = (
                shape["seq_len"] * shape["num_kv_heads"]
                * shape["head_dim"])
        elif variant == "mla_kv_cache":
            if normalized["cache_layout"] != "paged_mla":
                raise ValueError(
                    "compressed MLA cache requires paged_mla layout")
            expected_elements = 0 if all_pad else shape["seq_len"] * shape["compressed_dim"]
        elif variant == "dsa_fp8_index_cache":
            if normalized["cache_layout"] != "paged_mla_indexer":
                raise ValueError("DSA index cache layout is invalid")
            if normalized["quantization"] != (
                    "fp8_e4m3_with_ue8m0_scale"):
                raise ValueError("DSA index cache quantization is invalid")
            if "fused_index_key_norm" in normalized and (
                    normalized["fused_index_key_norm"] != "fp32_layernorm_with_affine"
                    or normalized["topk_capacity"] != 2048 or shape["key_dim"] != 128
                    or shape["scale_bytes_per_token"] != 4):
                raise ValueError("K3.1 fused cache writer requires 128 values plus one FP32 scale, top2048 and affine LayerNorm")
            expected_elements = 0 if all_pad else shape["seq_len"] * (
                shape["key_dim"] + shape["scale_bytes_per_token"])
        elif variant == "dsv4_compressed_state_cache":
            all_pad = normalized["cache_write_semantics"] == "all_PAD_no_store"
            if normalized["cache_write_semantics"] not in ("append", "all_PAD_no_store"):
                raise ValueError("KV_CACHE requires append or explicit all-PAD no-store semantics")
            if all_pad and (normalized.get("source_dummy_run") is not True
                    or normalized.get("cache_write_valid_rows") != 0):
                raise ValueError("all-PAD compressed cache writes require an explicit dummy run with zero valid rows")
            if normalized["cache_layout"] != "paged_dsv4_compressed":
                raise ValueError("DSV4 compressed state cache layout is invalid")
            quantization = normalized["quantization"]
            if quantization == "fp8_ds_mla":
                # Upstream fp8_ds_mla layout: 448B NoPE + 128B RoPE + 8B FP8
                # scale per compressed state (deepseek_v4/attention.py
                # MLAAttentionSpec state_content_bytes).
                expected_state_bytes = 584
            elif quantization == "mxfp8_ds_mla":
                expected_state_bytes = 528
            elif quantization == "fp8_e4m3_with_ue8m0_scale":
                # C4 indexer K cache: 128 e4m3 bytes + one FP32 scale per
                # 128 values (deepseek_v4/attention.py:993-997).
                expected_state_bytes = 132
            else:
                raise ValueError(
                    "DSV4 compressed state cache quantization is invalid: "
                    f"{quantization!r}")
            ratio = shape["compress_ratio"]
            if ratio not in (1, 2, 4, 128):
                raise ValueError(
                    "DSV4 compress_ratio must be one of 1, 2, 4, 128")
            stage = normalized["finish_stage"]
            if stage not in (None, "compress", "store"):
                raise ValueError("DSV4 finish_stage must be None, compress or store")
            if stage == "compress" and (ratio != 128 or expected_state_bytes != 584):
                raise ValueError("DSV4 split finish stages require C128 compress scratch storage")
            if stage == "store" and expected_state_bytes not in (528, 584):
                raise ValueError("DSV4 split finish stages require main-cache store storage")
            if ratio == 1 and expected_state_bytes not in (132, 528, 584) or ratio == 128 and expected_state_bytes != 584:
                raise NotImplementedError("DSV4 finish supports declared V4 C4/C128 or V4.1 C1/C2 storage")
            if shape["state_bytes"] != expected_state_bytes:
                raise ValueError(
                    f"DSV4 compressed state must be {expected_state_bytes} "
                    f"bytes under {quantization}")
            old_lens = _normalize_request_length_tuple(
                "state_old_lens", normalized["state_old_lens"],
                allow_zero=True)
            new_lens = _normalize_request_length_tuple(
                "state_new_lens", normalized["state_new_lens"],
                allow_zero=all_pad)
            if len(old_lens) != len(new_lens):
                raise ValueError(
                    "DSV4 compressed state old/new request lengths must "
                    "cover the same requests")
            for old_len, new_len in zip(old_lens, new_lens, strict=True):
                if new_len < old_len:
                    raise ValueError(
                        "DSV4 compressed state request lengths must be "
                        "monotonic within a step")
            if sum(new_lens) - sum(old_lens) != shape["seq_len"]:
                raise ValueError(
                    "DSV4 compressed state request length deltas must sum "
                    "to seq_len")
            # Upstream only finishes (RMSNorm + RoPE + FP8-quant + paged
            # store) a compressed state when a request crosses a
            # compress_ratio window boundary: per request
            # floor(new_len/ratio) - floor(old_len/ratio) states
            # (deepseek_v4/compressor.py DeepseekCompressor); a partial
            # window stays in the FP32 partial-state cache until it
            # completes.
            normalized["state_old_lens"] = old_lens
            normalized["state_new_lens"] = new_lens
            # element_count describes this stage's typed output: 512 FP32
            # scratch values for compress, packed record bytes for store.
            expected_elements = 0 if all_pad else sum(
                new_len // ratio - old_len // ratio
                for old_len, new_len in zip(old_lens, new_lens, strict=True)
            ) * (512 if stage == "compress" else shape["state_bytes"])
        elif variant == "dsv4_qnorm_rope_kv_insert":
            partial_context = ("mathematical_program" in normalized and normalized["mathematical_program"]
                == "vllm_0_30_dspark_partial_context_insert_v1")
            if (normalized["cache_write_semantics"] not in ("append", "all_PAD_no_store")
                    and not (partial_context and normalized["cache_write_semantics"] == "masked_target_context_overwrite")):
                raise ValueError("DSV4 fused cache requires append, all-PAD no-store or its exact partial DSpark overwrite program")
            if (normalized["cache_write_semantics"] == "all_PAD_no_store"
                    and (normalized.get("source_dummy_run") is not True
                        or normalized.get("cache_write_valid_rows") != 0
                        or normalized["slot_mapping_all_valid"] is not False)):
                raise ValueError("all-PAD SWA cache writes require a dummy run and invalid slots")
            if normalized["cache_layout"] != "paged_dsv4_swa":
                raise ValueError("DSV4 fused cache requires paged_dsv4_swa")
            if normalized["quantization"] not in ("fp8_ds_mla", "mxfp8_ds_mla"):
                raise ValueError("DSV4 fused cache requires fp8_ds_mla or mxfp8_ds_mla")
            partial_context = ("mathematical_program" in normalized and normalized["mathematical_program"]
                == "vllm_0_30_dspark_partial_context_insert_v1")
            if partial_context:
                valid = normalized["valid_token_count"]
                if (type(valid) is not int or not 1 <= valid <= 6
                        or shape["seq_len"] != 6 or shape["num_query_heads"] not in (8, 16)
                        or shape["padded_query_heads"] != 64
                        or type(normalized["slot_mapping_all_valid"]) is not bool
                        or normalized["slot_mapping_all_valid"] != (valid == 6)):
                    raise ValueError("DSpark partial context insert requires full six rows and explicit valid prefix1..6")
            elif (normalized["slot_mapping_all_valid"] is not True
                    and normalized["cache_write_semantics"] != "all_PAD_no_store"):
                raise ValueError("DSV4 fused cache requires valid token slots")
            expected_cache_bytes = 528 if normalized["quantization"] == "mxfp8_ds_mla" else 584
            if (shape["head_dim"] != 512 or shape["rope_dim"] != 64
                    or shape["cache_token_bytes"] != expected_cache_bytes):
                raise ValueError("DSV4 fused cache record layout disagrees with quantization")
            heads = shape["num_query_heads"]
            padded = shape["padded_query_heads"]
            if padded not in (8, 16, 32, 64, 128) or not 0 < heads <= padded:
                raise ValueError("DSV4 fused cache has invalid Q head padding")
            expected_elements = shape["seq_len"] * (heads + 1) * 512
        elif variant == "dsv4_compressor_state_cache":
            # FP32 partial kv/score states written once per token
            # (deepseek_v4/compressor.py _SAVE_PARTIAL_STATES_KERNEL):
            # 2*coff*head_dim fp32 values per state — 8192B (main C4),
            # 4096B (main C128) or 2048B (indexer C4, head_dim=128).
            all_pad = normalized["cache_write_semantics"] == "all_PAD_no_store"
            if normalized["cache_write_semantics"] not in ("append", "all_PAD_no_store"):
                raise ValueError("KV_CACHE requires append or explicit all-PAD no-store semantics")
            if all_pad and (normalized.get("source_dummy_run") is not True
                    or normalized.get("cache_write_valid_rows") != 0):
                raise ValueError("all-PAD partial-state writes require an explicit dummy run with zero valid rows")
            if normalized["cache_layout"] != "paged_dsv4_compressor_state":
                raise ValueError(
                    "DSV4 compressor state cache layout is invalid")
            if shape["state_bytes"] not in (2048, 4096, 8192):
                raise ValueError(
                    "DSV4 compressor state must be 2048, 4096 or 8192 bytes")
            expected_elements = 0 if all_pad else shape["seq_len"] * shape["state_bytes"]
        else:
            raise AssertionError(
                f"unhandled KV_CACHE variant: {variant!r}")
        if shape["element_count"] != expected_elements:
            raise ValueError(
                "KV_CACHE element_count disagrees with its typed "
                "cache representation")
    elif kind is KernelType.VECTOR and variant == "layernorm":
        if not isinstance(normalized["affine"], bool):
            raise TypeError("VECTOR/layernorm affine must be boolean")
        epsilon = normalized["epsilon"]
        if (isinstance(epsilon, bool)
                or not isinstance(epsilon, (int, float))
                or not math.isfinite(epsilon)
                or epsilon <= 0):
            raise ValueError("VECTOR/layernorm epsilon must be positive")
        normalized["epsilon"] = float(epsilon)
    elif kind is KernelType.VECTOR and variant == "mla_rope":
        if normalized["rope_layout"] != "interleaved":
            raise ValueError("VECTOR/mla_rope requires interleaved layout")
        if normalized["rope_type"] not in ("default", "deepseek_yarn"):
            raise ValueError("VECTOR/mla_rope has unsupported rope_type")
        theta = normalized["rope_theta"]
        if (isinstance(theta, bool)
                or not isinstance(theta, (int, float))
                or not math.isfinite(theta) or theta <= 0):
            raise ValueError("VECTOR/mla_rope rope_theta must be positive")
        normalized["rope_theta"] = float(theta)
        expected_elements = (
            shape["seq_len"]
            * (shape["num_query_heads"] + shape["num_key_heads"])
            * shape["head_dim"]
        )
        if shape["element_count"] != expected_elements:
            raise ValueError(
                "VECTOR/mla_rope element_count disagrees with head geometry")
        yarn_names = (
            "rope_factor", "rope_original_max_position_embeddings",
            "rope_beta_fast", "rope_beta_slow", "rope_mscale",
            "rope_mscale_all_dim",
        )
        if normalized["rope_type"] == "default":
            if any(normalized[name] is not None for name in yarn_names):
                raise ValueError("default MLA RoPE cannot carry YaRN fields")
        elif normalized["rope_type"] == "deepseek_yarn":
            if any(normalized[name] is None for name in yarn_names):
                raise ValueError("DeepSeek YaRN requires every scaling field")
            original_max = normalized[
                "rope_original_max_position_embeddings"]
            if (isinstance(original_max, bool)
                    or not isinstance(original_max, int)
                    or original_max <= 0):
                raise ValueError(
                    "DeepSeek YaRN original max position must be positive")
            for name in (
                    "rope_factor", "rope_beta_fast", "rope_beta_slow"):
                value = normalized[name]
                if (isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or value <= 0):
                    raise ValueError(
                        f"DeepSeek YaRN {name} must be finite and positive")
                normalized[name] = float(value)
            # DeepSeek-V4 hard-disables the YaRN attention scale
            # (mscale=mscale_all_dim=0 in deepseek_v4 config), so zero is
            # a valid "disabled" value alongside the positive scaling used
            # by DeepSeek-V3.
            for name in ("rope_mscale", "rope_mscale_all_dim"):
                value = normalized[name]
                if (isinstance(value, bool)
                        or not isinstance(value, (int, float))
                        or not math.isfinite(value)
                        or value < 0):
                    raise ValueError(
                        f"DeepSeek YaRN {name} must be finite and "
                        "non-negative")
                normalized[name] = float(value)
            if normalized["rope_beta_fast"] <= normalized["rope_beta_slow"]:
                raise ValueError(
                    "DeepSeek YaRN beta_fast must exceed beta_slow")
        else:
            raise AssertionError(
                f"unhandled MLA RoPE type: {normalized['rope_type']!r}")
    elif kind is KernelType.VECTOR and variant == "dsv41_save_compress_norm":
        old = _normalize_request_length_tuple("state_old_lens", normalized["state_old_lens"], allow_zero=True)
        new = _normalize_request_length_tuple("state_new_lens", normalized["state_new_lens"], allow_zero=False)
        ring = normalized["ring_rows"]
        ratio = shape["compress_ratio"]
        if (compute_dtype != "bf16" or shape["hidden"] != 512 or shape["element_count"] != 512 * shape["rows"]
                or len(old) != len(new) or len(old) != shape["batch"]
                or any(b <= a for a, b in zip(old, new)) or sum(new) - sum(old) != shape["rows"]
                or ratio not in (1, 2) or type(ring) is not int
                or (ring != 0 if ratio == 1 else ring <= 0)):
            raise ValueError("V4.1 save/compress/norm requires complete valid C1/C2 requests and BF16 latent rows")
        normalized["state_old_lens"], normalized["state_new_lens"] = old, new
    elif kind is KernelType.VECTOR and variant == "dsv4_short_context_topk":
        optional.add("mathematical_program")
        if (shape["compress_ratio"] not in (1, 2, 4)
                or isinstance(normalized["position_bytes"], bool)
                or not isinstance(normalized["position_bytes"], int)
                or normalized["position_bytes"] != 8):
            raise ValueError("V4 short-context fill requires C1/C2/C4 and int64 positions")
        if shape["dtype_bytes"] != 4 or shape["element_count"] != shape["seq_len"] * shape["topk_capacity"]:
            raise ValueError("V4 short-context fill requires complete INT32 topk output rows")
    elif kind is KernelType.VECTOR and variant in (
            "dsv32_draft_argmax", "dsv32_draft_id_cast", "dsv32_draft_row_select", "dsv32_draft_buffer_copy", "dsv32_draft_token_stack", "dsv32_draft_id_scatter", "dsv32_draft_prepare_next_ids", "dsv32_draft_prepare_sample_indices", "dsv32_draft_seq_rollback", "dsv32_draft_step_metadata"):
        if normalized["sampling_source"] == "vllm_0_30_dspark_full_vocab_greedy_bf16":
            if (variant != "dsv32_draft_argmax" or compute_dtype != "bf16"
                    or not 1 <= shape["rows"] <= 16 or shape["vocab"] != 129280):
                raise ValueError("DSpark greedy source requires BF16 argmax over 1..16 full 129280-value rows")
        elif normalized["sampling_source"] != "vllm_0_30_legacy_full_logits_greedy":
            raise ValueError("draft sampling requires an explicit recognized full-logits greedy source")
        width = (shape["vocab"] if variant == "dsv32_draft_argmax" else
                 shape["proposal_depth"] if variant == "dsv32_draft_token_stack" else
                 shape["sampled_width"] if variant == "dsv32_draft_prepare_next_ids" else
                 shape["hidden"] if variant in ("dsv32_draft_row_select", "dsv32_draft_buffer_copy") else 1)
        expected_elements = shape["rows"] * width
        if shape["element_count"] != expected_elements:
            raise ValueError("draft sampling must cover complete rows")
        if (variant in ("dsv32_draft_prepare_sample_indices", "dsv32_draft_seq_rollback")
                and normalized["index_preparation_mode"] not in
                ("ordinary_query_end", "padded_spec", "unbound_metadata")):
            raise ValueError("draft index preparation requires a declared metadata mode")
        if variant == "dsv32_draft_step_metadata":
            if not isinstance(normalized["positions_alias_output"], bool):
                raise TypeError("draft metadata position alias must be boolean")
            if shape["input_batch_size"] < shape["rows"]:
                raise ValueError("draft metadata input batch cannot truncate real rows")
        if variant == "dsv32_draft_token_stack" and shape["proposal_depth"] <= 1:
            raise ValueError("draft token stack requires multiple proposal passes; depth1 returns a view")
        if variant == "dsv32_draft_id_scatter":
            indices = normalized["selected_indices"]
            if not isinstance(indices, (tuple, list)) or len(indices) != shape["rows"]:
                raise ValueError("draft ID scatter requires one destination index per row")
            if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
                raise TypeError("draft ID scatter requires integer indices")
            if (any(not 0 <= index < shape["destination_rows"] for index in indices)
                    or any(left >= right for left, right in zip(indices, indices[1:]))):
                raise ValueError("draft ID scatter indices must increase within destination rows")
            normalized["selected_indices"] = tuple(indices)
        elif variant == "dsv32_draft_row_select":
            if normalized["selection_role"] not in ("logits_hidden", "recurrent_hidden", "positions", "topk_indices"):
                raise ValueError("draft row selection requires an explicit source role")
            indices = normalized["selected_indices"]
            if not isinstance(indices, (tuple, list)) or len(indices) != shape["rows"]:
                raise ValueError("draft row selection requires one index per selected row")
            if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
                raise TypeError("draft row selection requires integer indices")
            if (any(not 0 <= index < shape["source_rows"] for index in indices)
                    or any(left >= right for left, right in zip(indices, indices[1:]))):
                raise ValueError("draft row selection indices must be increasing within source rows")
            if normalized["selection_role"] == "positions" and shape["hidden"] != 1:
                raise ValueError("draft position selection requires scalar positions")
            normalized["selected_indices"] = tuple(indices)
        elif variant == "dsv32_draft_buffer_copy":
            if normalized["copy_role"] not in (
                    "input_ids", "hidden_states", "topk_indices", "target_token_ids_shift", "target_hidden_states", "positions", "slot_mapping"):
                raise ValueError("draft buffer copy requires an explicit source role")
            if normalized["copy_role"] in ("input_ids", "target_token_ids_shift", "positions", "slot_mapping") and shape["hidden"] != 1:
                raise ValueError("draft ID buffer copy requires scalar IDs")
    elif kind is KernelType.VECTOR and variant == "vllm_rejection_logits_materialize":
        if normalized["sampling_source"] != "vllm_0_30_rejection_raw_logits_bf16":
            raise ValueError("rejection materialization requires an explicit raw-logits source")
        stage = normalized["materialization_stage"]
        if stage not in ("bonus_select", "bonus_raw_cast", "bonus_work_cast",
                         "target_select", "target_cast", "target_clone"):
            raise ValueError("unknown rejection materialization stage")
        if shape["element_count"] != shape["rows"] * shape["vocab"]:
            raise ValueError("rejection materialization must cover complete vocabulary rows")
        indices = normalized["selected_indices"]
        if not isinstance(indices, (tuple, list)):
            raise TypeError("rejection materialization indices must be a sequence")
        if stage in ("bonus_select", "target_select"):
            if (len(indices) != shape["rows"]
                    or any(type(index) is not int for index in indices)):
                raise ValueError("rejection selection requires one integer index per row")
            if (any(not 0 <= index < shape["source_rows"] for index in indices)
                    or any(left >= right for left, right in zip(indices, indices[1:]))):
                raise ValueError("rejection selection requires increasing in-bounds indices")
        elif indices or shape["source_rows"] != shape["rows"]:
            raise ValueError("rejection cast/clone consumes its complete materialized input")
        normalized["selected_indices"] = tuple(indices)
    elif kind is KernelType.VECTOR and variant == "vllm_attention_state_merge":
        program = normalized["mathematical_program"]
        masked = program == "vllm_0_27_1_masked_context_merge_v1"
        if not masked and program not in ("vllm_0_30_nonempty_lse_merge_flops_bytes_v1", "sglang_0_5_19_empty_prefix_lse_merge_flops_bytes_v1"):
            raise ValueError("attention state merge requires its explicit nonempty mathematical program")
        if masked != ("empty_suffix_rows" in normalized):
            raise ValueError("masked context merge requires its declared empty suffix rows")
        if masked and (type(normalized["empty_suffix_rows"]) is not int or not normalized["output_lse"]
                or not 1 <= normalized["empty_suffix_rows"] < shape["rows"]):
            raise ValueError("masked context merge requires some live suffix rows and an LSE output")
        if program == "sglang_0_5_19_empty_prefix_lse_merge_flops_bytes_v1" or masked and "empty_prefix_rows" in normalized:
            if ("empty_prefix_rows" not in normalized or type(normalized["empty_prefix_rows"]) is not int
                    or not 1 <= normalized["empty_prefix_rows"] <= shape["rows"]
                    or masked and normalized["empty_prefix_rows"] > normalized["empty_suffix_rows"]):
                raise ValueError("empty-prefix merge requires its exact positive number of zero-O/negative-infinity-LSE rows")
        elif "empty_prefix_rows" in normalized:
            raise ValueError("nonempty attention merge cannot declare empty prefix rows")
        if type(normalized["output_lse"]) is not bool:
            raise TypeError("attention state merge output_lse must be boolean")
        if shape["element_count"] != shape["rows"] * shape["heads"] * shape["head_dim"]:
            raise ValueError("attention state merge must cover every output element")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_nope_context":
        stage = normalized["stage"]
        if stage not in ("q_kv_norm", "key_cache_concat", "output_gate", "context_gather", "context_key_concat", "merge",
                         "context_output_copy", "context_lse_copy", "context_partial_merge"):
            raise ValueError("K3 context vector requires an explicit source stage")
        rows, context, heads, block = (shape[name] for name in ("rows", "context_rows", "heads", "block_size"))
        capacity, slots, table = (normalized[name] for name in ("cache_capacity_tokens", "slot_mapping", "context_block_table"))
        chunk_fields = {"context_start", "context_length"} & set(normalized)
        if chunk_fields and chunk_fields != {"context_start", "context_length"}:
            raise ValueError("K3 context chunk requires both start and total length")
        start = normalized["context_start"] if chunk_fields else 0
        total = normalized["context_length"] if chunk_fields else context
        if (type(start) is not int or type(total) is not int or not 0 <= start < total < 2**31
                or start + context > total or start % block):
            raise ValueError("K3 context chunk must be aligned and contained in its complete INT32 prefix")
        if stage in ("context_output_copy", "context_lse_copy", "context_partial_merge"):
            if not chunk_fields:
                raise ValueError("K3 context accumulation requires explicit chunk metadata")
            if ((stage == "context_partial_merge" and start == 0)
                    or (stage in ("context_output_copy", "context_lse_copy") and start != 0)):
                raise ValueError("K3 context continuation must merge; only the first chunk initializes copies")
        if (rows < 512 or context <= 0 or block <= 0 or block >= 2**31 or block & (block - 1)
                or heads != 96 or (shape["q_lora_rank"], shape["kv_lora_rank"]) != (1536, 512)
                or type(capacity) is not int or capacity <= 0 or capacity % block
                or not isinstance(table, (list, tuple)) or len(table) != -(-total // block)
                or any(type(index) is not int or not 0 <= index < min(capacity // block, 2**31) for index in table)
                or len(set(table)) != len(table)
                or not isinstance(slots, (list, tuple)) or len(slots) != rows
                or any(type(slot) is not int or not 0 <= slot < min(capacity, 2**63) for slot in slots)
                or len(set(slots)) != rows):
            raise ValueError("K3 context requires exact TP1 geometry and valid INT32 paged history/distinct INT64 new slots")
        history = {table[position // block] * block + position % block for position in range(total)}
        if history.intersection(slots):
            raise ValueError("K3 context new writes must not overwrite gathered history")
        normalized["slot_mapping"], normalized["context_block_table"] = tuple(slots), tuple(table)
        eps = normalized["rms_norm_eps"]
        if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("K3 context requires a positive finite RMSNorm epsilon")
        elements = {"q_kv_norm": rows * 2048, "key_cache_concat": rows * (heads * 192 + 576),
                    "output_gate": rows * heads * 128, "context_gather": context * 576,
                    "context_key_concat": context * heads * 192, "merge": rows * heads * 128,
                    "context_output_copy": rows * heads * 128, "context_lse_copy": rows * heads,
                    "context_partial_merge": rows * heads * 128}[stage]
        expected_dtype = "fp32" if stage == "context_lse_copy" else "bf16"
        if shape["element_count"] != elements or compute_dtype != expected_dtype:
            raise ValueError("K3 context requires complete BF16 source outputs and FP32 LSE side roles")
    elif kind is KernelType.VECTOR and variant in K3_NOPE_VARIANTS:
        stage = normalized["stage"]
        concat_stages = {
            "kimi_k3_nope_prefill": ("key_cache_concat",),
            "kimi_k3_nope_decode": ("query_cache_concat",),
            "kimi_k3_nope_mixed": ("key_cache_concat", "query_cache_concat"),
        }[variant]
        if stage not in ("q_kv_norm", *concat_stages, "output_gate"):
            raise ValueError("K3 NoPE requires an explicit source stage for its prefill/decode branch")
        slots, capacity = normalized["slot_mapping"], normalized["cache_capacity_tokens"]
        if (type(capacity) is not int or capacity <= 0
                or not isinstance(slots, (tuple, list)) or len(slots) != shape["rows"]
                or any(type(slot) is not int or not 0 <= slot < min(capacity, 2**63) for slot in slots)
                or len(set(slots)) != len(slots)):
            raise ValueError("K3 NoPE prefill requires distinct valid nonnegative INT64 slot mappings")
        normalized["slot_mapping"] = tuple(slots)
        eps = normalized["rms_norm_eps"]
        if type(eps) not in (int, float) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("K3 NoPE prefill requires a positive finite RMSNorm epsilon")
        if (shape["rows"] <= 0 or shape["heads"] <= 0 or 96 % shape["heads"]
                or (shape["q_lora_rank"], shape["kv_lora_rank"]) != (1536, 512)):
            raise ValueError("K3 NoPE prefill requires exact checkpoint latent/head geometry")
        per_row = (2048 if stage == "q_kv_norm" else
                   shape["heads"] * 192 + 576 if stage == "key_cache_concat" else
                   shape["heads"] * 576 if stage == "query_cache_concat" else shape["heads"] * 128)
        if shape["element_count"] != shape["rows"] * per_row:
            raise ValueError("K3 NoPE prefill element count must preserve its complete source outputs")
    elif kind is KernelType.VECTOR and variant in ("kimi_k3_kda_prefill", "kimi_k3_kda_mixed", "kimi_k3_kda_context_prefill"):
        stage = normalized["stage"]
        if stage not in ("q_convolution", "k_convolution", "v_convolution", "initial_state", "chunk",
                         "final_state_scatter", "output_copy", "output_norm"):
            raise ValueError("K3 KDA prefill requires an explicit source stage")
        indices, slots = normalized["state_indices"], normalized["state_pool_slots"]
        packed = "packed_prefill" in normalized
        if packed and (normalized["packed_prefill"] is not True or _is_kda_chunk_source(kind, variant, normalized)):
            raise ValueError("packed KDA prefill is an explicit logical workload projection")
        if not isinstance(indices, (tuple, list)):
            raise TypeError("KDA state indices must be a sequence")
        sequences = len(indices) if variant == "kimi_k3_kda_mixed" else 1
        if variant == "kimi_k3_kda_mixed" and sequences < 2:
            raise ValueError("packed mixed KDA requires multiple sequences")
        if (type(slots) is not int or not sequences < slots <= 2**31
                or not isinstance(indices, (tuple, list)) or len(indices) != sequences
                or any(type(index) is not int or not 0 < index < slots for index in indices)
                or len(set(indices)) != sequences):
            raise ValueError("K3 KDA chunk requires distinct positive INT32 state indices, not null/padding")
        normalized["state_indices"] = tuple(indices)
        loc = normalized["query_start_loc"]
        if (not isinstance(loc, (tuple, list)) or any(type(value) is not int for value in loc)
                or len(loc) != sequences + 1 or loc[0] != 0 or loc[-1] != shape["rows"]
                or any(a >= b for a, b in zip(loc, loc[1:]))):
            raise ValueError("K3 KDA chunk requires complete declared INT32 query segments")
        normalized["query_start_loc"] = tuple(loc)
        flags = normalized["has_initial_state"]
        if sequences == 1:
            valid_flags = flags is (variant == "kimi_k3_kda_context_prefill")
        else:
            valid_flags = (isinstance(flags, (tuple, list)) and len(flags) == sequences
                           and all(type(flag) is bool for flag in flags)
                           and (packed or _is_kda_chunk_source(kind, variant, normalized) or any(flags)))
            if valid_flags:
                normalized["has_initial_state"] = tuple(flags)
        if (not valid_flags or type(normalized["gate_lower_bound"]) not in (int, float)
                or not -5 <= normalized["gate_lower_bound"] < 0
                or not 0 < shape["rows"] < 2**31
                or shape["heads"] <= 0 or shape["head_dim"] != 128):
            raise ValueError("K3 KDA chunk requires full/tail64-token chunks, valid initial-state flags, D128 and a bounded gate")
        elements = (sequences * shape["heads"] * 128**2 if stage in ("initial_state", "final_state_scatter")
                    else shape["rows"] * shape["heads"] * 128)
        if shape["element_count"] != elements:
            raise ValueError("K3 KDA prefill element count must preserve its complete source output")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_kda_decode":
        if normalized["stage"] not in ("convolution", "recurrent", "output_copy", "output_norm"):
            raise ValueError("K3 KDA decode requires an explicit source stage")
        if "spec_depth" in normalized:
            _normalize_kda_verification(normalized, shape)
        else:
            slots = normalized["state_pool_slots"]
            indices = normalized["state_indices"]
            if (type(slots) is not int or slots <= 1
                    or not isinstance(indices, (tuple, list)) or len(indices) != shape["rows"]
                    or any(type(index) is not int for index in indices)):
                raise ValueError("K3 KDA decode requires one integer state index per row and a positive pool")
            if any(not 0 < index < slots for index in indices) or len(set(indices)) != len(indices):
                raise ValueError("K3 KDA decode supports distinct positive active state indices only; null/padding is separate")
            normalized["state_indices"] = tuple(indices)
            if "source_component" in normalized and (
                    shape["rows"] * shape["heads"] > 65535
                    or any(index >= 2**31 for index in indices)):
                raise ValueError("ordinary K3 decode exceeds its CUDA grid or INT32 state-index domain")
        if (shape["head_dim"] != 128 or shape["heads"] <= 0
                or shape["rows"] <= 0 or shape["element_count"] != shape["rows"] * shape["heads"] * 128):
            raise ValueError("KDA source math requires 128-wide heads and complete rows")
        if type(normalized["gate_lower_bound"]) not in (int, float) or not -5 <= normalized["gate_lower_bound"] < 0:
            raise ValueError("K3 KDA decode requires the bounded gate in [-5,0)")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_situ":
        if (type(normalized["activation_beta"]) not in (int, float)
                or type(normalized["activation_linear_beta"]) not in (int, float)
                or normalized["activation_beta"] != 4.0
                or normalized["activation_linear_beta"] != 25.0):
            raise ValueError("exact K3 SiTU requires beta4 and linear beta25")
        if (shape["rows"] <= 0 or shape["intermediate"] <= 0
                or shape["element_count"] != shape["rows"] * shape["intermediate"]):
            raise ValueError("K3 SiTU requires complete positive output rows")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_attn_res":
        for name in ("num_blocks", "block_write_idx", "block_capacity"):
            if type(normalized[name]) is not int:
                raise TypeError(f"K3 attention residual {name} must be integer")
        for name in ("has_delta", "apply_output_norm"):
            if type(normalized[name]) is not bool:
                raise TypeError(f"K3 attention residual {name} must be boolean")
        if (not 0 <= normalized["num_blocks"] <= normalized["block_capacity"]
                or not -1 <= normalized["block_write_idx"] < normalized["block_capacity"]
                or normalized["block_capacity"] <= 0
                or (normalized["block_write_idx"] >= 0
                    and normalized["block_write_idx"] != normalized["num_blocks"])):
            raise ValueError("K3 attention residual requires valid initialized blocks and append-only writes")
        if (shape["hidden"] != 7168 or shape["rows"] <= 0
                or shape["element_count"] != shape["rows"] * shape["hidden"]):
            raise ValueError("K3 attention residual requires complete exact-checkpoint hidden rows")
    elif kind is KernelType.VECTOR and variant == "vllm_logits_gather_reorder":
        if (normalized["model_execution_version"] not in ("vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_30_0", "vllm_0_27_1")
                or shape["rows"] <= 1 or shape["tensor_parallel_size"] <= 1
                or shape["vocab"] % shape["tensor_parallel_size"]
                or shape["vocab"] // shape["tensor_parallel_size"] <= 1 or shape["dtype_bytes"] != 2
                or shape["element_count"] != shape["rows"] * shape["vocab"]):
            raise ValueError("logits gather reorder requires complete multirow TP vocabulary at its declared vLLM source")
    elif kind is KernelType.VECTOR and variant == "vllm_mtp_eager":
        if (normalized["model_execution_version"] not in ("vllm_0_11_0", "vllm_0_27_1", "vllm_0_30_0", "sglang_0_5_19")
                or shape["rows"] <= 0 or shape["width"] <= 0 or shape["source_rows"] <= 0
                or shape["element_count"] != shape["rows"] * shape["width"]):
            raise ValueError("MTP eager operation requires its explicit source version and positive row geometry")
        operations = {"copy", "concat", "gather", "scatter", "argmax", "cast_ids", "stack", "fill", "compare",
            "logical_and", "sum", "cumsum", "unary", "subtract", "promote_subtract", "promote_add", "where", "where_zero", "where_promote",
            "masked_fill", "row_gather", "rejection", "cast_fp32", "prepare_next_padded", "prepare_inputs_padded", "step_metadata",
            "cast_int64", "promote_concat", "eagle_tree_build", "eagle_tree_verify", "eagle_bonus",
            "eagle_max", "eagle_eh_norm", "eagle_softmax", "eagle_positions", "eagle_topk1_partial", "eagle_topk1_finalize",
            "dspark_aux_mean", "dspark_repeat_hc", "dspark_sigmoid", "dspark_swa_indices", "dspark_zero_query", "dspark_greedy_verify", "dspark_roundtrip_prepare"}
        operation = normalized["operation"]
        if operation not in operations:
            raise ValueError("unsupported MTP eager source operation")
        if operation == "dspark_roundtrip_prepare":
            if (normalized["model_execution_version"] != "vllm_0_30_0"
                    or type(normalized["num_speculative_tokens"]) is not int
                    or normalized["num_speculative_tokens"] != 5
                    or type(normalized["accepted_drafts"]) is not int
                    or not 0 <= normalized["accepted_drafts"] <= 5
                    or shape["rows"] != 1 or shape["width"] != 6 or shape["source_rows"] != 6
                    or shape["dtype_bytes"] != 8):
                raise ValueError("DSpark roundtrip metadata requires vLLM0.30 B1 N6 K5, INT64 positions and explicit A0..5")
        if operation == "dspark_greedy_verify":
            if (normalized["model_execution_version"] != "vllm_0_30_0"
                    or type(normalized["num_speculative_tokens"]) is not int
                    or normalized["num_speculative_tokens"] != 5
                    or type(normalized["accepted_drafts"]) is not int
                    or not 0 <= normalized["accepted_drafts"] <= 5
                    or shape["rows"] != 1 or shape["width"] != 6 or shape["source_rows"] != 6
                    or shape["dtype_bytes"] != 4):
                raise ValueError("DSpark greedy prefix projection requires vLLM0.30 B1 K5, INT32 drafts and explicit A0..5")
        if operation == "dspark_zero_query":
            if (normalized["model_execution_version"] != "vllm_0_30_0"
                    or shape["source_rows"] != shape["rows"] or shape["width"] not in (4096, 8192)
                    or shape["dtype_bytes"] != 2):
                raise ValueError("DSpark dummy Q zeros require vLLM0.30 BF16 localheads8/16 x512 and exact rows")
        if operation == "dspark_swa_indices":
            kv_lens = normalized["kv_lens"]
            if (normalized["model_execution_version"] != "vllm_0_30_0"
                    or type(normalized["num_speculative_tokens"]) is not int
                    or normalized["num_speculative_tokens"] != 5
                    or shape["rows"] != 5 * shape["source_rows"] or shape["width"] != 192
                    or shape["dtype_bytes"] != 4
                    or not isinstance(kv_lens, (tuple, list)) or len(kv_lens) != shape["source_rows"]
                    or any(type(kv) is not int or not 5 <= kv < 2**31 for kv in kv_lens)):
                raise ValueError("DSpark SWA indices require vLLM0.30 all-valid block5, width192 and real KV bounds")
            normalized["kv_lens"] = tuple(kv_lens)
        if operation in ("dspark_aux_mean", "dspark_repeat_hc", "dspark_sigmoid"):
            if normalized["model_execution_version"] != "vllm_0_30_0":
                raise ValueError("DSpark mathematical primitives require the explicit vLLM0.30 source")
            expected_source_rows = (4 * shape["rows"] if operation == "dspark_aux_mean"
                else shape["rows"] // 4 if operation == "dspark_repeat_hc" else shape["rows"])
            if (shape["source_rows"] != expected_source_rows
                    or (operation == "dspark_repeat_hc" and shape["rows"] % 4)
                    or shape["dtype_bytes"] != (4 if operation == "dspark_sigmoid" else 2)):
                raise ValueError("DSpark primitives require exact hc4 input/output rows and typed storage")
        sglang = normalized["model_execution_version"] == "sglang_0_5_19"
        eagle_operations = {"cast_int64", "promote_concat", "eagle_tree_build", "eagle_tree_verify",
            "eagle_bonus", "eagle_max", "eagle_eh_norm", "eagle_softmax", "eagle_positions", "eagle_topk1_partial", "eagle_topk1_finalize"}
        if sglang:
            eagle = normalized["eagle_source"] in ("topk1_steps1_eager", "topk1_steps2_eager")
            if normalized["eagle_source"] not in (None, "topk1_steps1_eager", "topk1_steps2_eager"):
                raise ValueError("SGLang typed operations require the declared topk1 one/two-step eager source")
            allowed = {"cumsum", "unary", "gather"} | ({"copy", "fill", "concat", "promote_add"} | eagle_operations if eagle else set())
            if (operation not in allowed
                    or (operation in ("cumsum", "unary") and (shape["width"] != 1 or shape["source_rows"] != shape["rows"]))
                    or (operation == "unary" and compute_dtype not in (("int32", "int64") if eagle else ("int64",)))
                    or (operation == "gather" and (compute_dtype not in (("bf16", "fp32", "int32", "int64") if eagle else ("bf16",))
                        or normalized["index_bytes"] not in ((4, 8) if eagle else (8,))))):
                raise ValueError("SGLang typed source operation, dtype or geometry is outside its declared scope")
            if operation in ("promote_concat", "eagle_tree_build", "eagle_tree_verify", "eagle_bonus"):
                width = 3 if normalized["eagle_source"] == "topk1_steps2_eager" else 2
                if shape["width"] != width:
                    raise ValueError("SGLang EAGLE requires its explicit source chain width")
            if operation == "eagle_tree_verify":
                accepted = normalized["accepted_drafts"]
                if type(accepted) is int:
                    if not 0 <= accepted < shape["width"]:
                        raise ValueError("SGLang chain verify requires a bounded accepted-draft scenario")
                elif (not isinstance(accepted, tuple) or len(accepted) != shape["rows"]
                        or any(type(value) is not int or not 0 <= value < shape["width"] for value in accepted)):
                    raise ValueError("SGLang chain verify requires one bounded accepted-draft count per request")
            if operation == "eagle_positions":
                queries = normalized["query_lens"]
                if (not isinstance(queries, tuple) or len(queries) != shape["rows"]
                        or any(type(query) is not int or query <= 0 for query in queries) or max(queries) != shape["width"]):
                    raise ValueError("SGLang draft positions require complete positive per-request query lengths")
            if operation in ("eagle_topk1_partial", "eagle_topk1_finalize"):
                if normalized["eagle_source"] != "topk1_steps2_eager":
                    raise ValueError("SGLang split topk1 is bound to the declared two-step draft-decode source")
                if operation == "eagle_topk1_finalize" and type(normalized["write_draft_token"]) is not bool:
                    raise ValueError("SGLang split topk1 requires its explicit optional draft-column write")
            if operation == "eagle_eh_norm" and (type(normalized["epsilon"]) not in (int, float)
                    or not math.isfinite(normalized["epsilon"]) or normalized["epsilon"] <= 0):
                raise ValueError("SGLang fused EH norm requires a finite positive source epsilon")
            if operation == "eagle_eh_norm" and (not 256 < shape["width"] <= 8192 or shape["width"] % 256):
                raise ValueError("SGLang fused EH norm requires the supported source hidden geometry")
        elif operation == "cumsum" or operation in eagle_operations:
            raise ValueError("this typed operation is bound only to the declared SGLang source")
        if operation in ("cast_fp32", "prepare_next_padded", "prepare_inputs_padded", "step_metadata") and normalized["model_execution_version"] not in ("vllm_0_27_1", "vllm_0_30_0"):
            raise ValueError("MTP fused preparation and FP32 cast require the explicit0.27.1 or0.30.0 source")
        allowed_dtypes = {
            "copy": ("bf16", "int32", "int64"), "concat": ("int32",),
            "gather": ("bf16", "int32", "int64"), "scatter": ("int32",),
            "argmax": ("bf16", "fp32"), "cast_ids": ("int64",), "stack": ("int64",),
            "fill": ("bool", "int32", "int64"), "compare": ("int32", "int64"),
            "logical_and": ("bool",), "sum": ("bool",), "cumsum": ("int32",), "unary": ("int32", "int64"),
            "subtract": ("int32", "int64"), "promote_subtract": ("int32",), "promote_add": ("int32",),
            "where": ("int32", "int64"), "where_zero": ("int64",), "where_promote": ("int64",),
            "masked_fill": ("int32", "int64"), "row_gather": ("int32",), "rejection": ("int32",),
            "cast_fp32": ("bf16",), "prepare_next_padded": ("int32",),
            "prepare_inputs_padded": ("int32",), "step_metadata": ("int64",),
            "dspark_aux_mean": ("bf16",), "dspark_repeat_hc": ("bf16",), "dspark_sigmoid": ("fp32",),
            "dspark_swa_indices": ("int32",), "dspark_zero_query": ("bf16",),
            "dspark_greedy_verify": ("int32",), "dspark_roundtrip_prepare": ("int64",)}
        if normalized["model_execution_version"] in ("vllm_0_27_1", "vllm_0_30_0"):
            allowed_dtypes["copy"] = (*allowed_dtypes["copy"], "fp32")
        if sglang and normalized["eagle_source"] in ("topk1_steps1_eager", "topk1_steps2_eager"):
            allowed_dtypes.update({"copy": ("bf16", "fp32", "int32", "int64"), "concat": ("int64",),
                "gather": ("bf16", "fp32", "int32", "int64"), "fill": ("bool", "fp32", "int32", "int64"),
                "cast_int64": ("int32",), "promote_concat": ("int32",), "eagle_tree_build": ("int64",),
                "eagle_tree_verify": ("int64",), "eagle_bonus": ("int32",), "eagle_max": ("fp32",),
                "eagle_eh_norm": ("bf16",), "eagle_softmax": ("fp32",), "eagle_positions": ("int32",),
                "eagle_topk1_partial": ("fp32",), "eagle_topk1_finalize": ("fp32",)})
        if sglang and normalized["eagle_source"] == "topk1_steps2_eager":
            allowed_dtypes["fill"] = (*allowed_dtypes["fill"], "bf16")
        if compute_dtype not in allowed_dtypes[operation]:
            raise ValueError("MTP eager operation input dtype disagrees with its declared source")
        if operation in ("gather", "scatter"):
            indices = normalized["selected_indices"]
            if (normalized["index_bytes"] not in (4, 8) or type(normalized["index_bytes"]) is not int
                    or not isinstance(indices, (tuple, list)) or len(indices) != shape["rows"]
                    or any(type(index) is not int or not 0 <= index < shape["source_rows"] for index in indices)):
                raise ValueError("MTP eager indexing requires explicit typed in-bounds row indices")
            normalized["selected_indices"] = tuple(indices)
            if "source_index_rank" in normalized:
                rank = normalized["source_index_rank"]
                if (type(rank) is not int or rank not in (1, 2)
                        or (rank == 1 and shape["width"] != 1)
                        or (operation == "scatter" and rank != 1)):
                    raise ValueError("MTP indexing rank disagrees with its operand extents")
            if operation == "scatter" and len(set(indices)) != len(indices):
                raise ValueError("MTP eager ID scatter requires distinct destination indices")
        elif operation == "masked_fill":
            if type(normalized["masked_rows"]) is not int or not 0 <= normalized["masked_rows"] <= shape["rows"]:
                raise ValueError("MTP eager mask requires a declared number of selected rows")
        elif operation == "rejection":
            verified, accepted = normalized["verified_tokens"], normalized["accepted_tokens"]
            if (not isinstance(verified, (tuple, list)) or not isinstance(accepted, (tuple, list))
                    or len(verified) != shape["rows"] or len(accepted) != shape["rows"]
                    or any(type(v) is not int or type(a) is not int or not 0 <= a <= v < shape["width"]
                        for v, a in zip(verified, accepted))):
                raise ValueError("MTP rejection requires one explicit valid acceptance assumption per row")
            normalized["verified_tokens"], normalized["accepted_tokens"] = tuple(verified), tuple(accepted)
        elif operation == "prepare_next_padded":
            counts, discarded = normalized["valid_sampled_counts"], normalized["discarded_rows"]
            if (type(normalized["vocab_size"]) is not int or not 0 < normalized["vocab_size"] < 2**31
                    or not isinstance(counts, (tuple, list)) or not isinstance(discarded, (tuple, list))
                    or len(counts) != shape["rows"] or len(discarded) != shape["rows"]
                    or any(type(count) is not int or not 0 <= count <= shape["width"]
                        or type(flag) is not bool or (flag and count != 0) for count, flag in zip(counts, discarded))
                    or shape["source_rows"] != shape["rows"]):
                raise ValueError("MTP padded next-token preparation requires explicit valid/discard row scenarios")
            normalized["valid_sampled_counts"], normalized["discarded_rows"] = tuple(counts), tuple(discarded)
        elif operation == "step_metadata":
            if (any(type(normalized[name]) is not int or normalized[name] <= 0
                    for name in ("block_size", "max_model_len", "block_table_columns"))
                    or normalized["block_table_columns"] < -(-normalized["max_model_len"] // normalized["block_size"])
                    or shape["width"] != 1 or shape["source_rows"] != shape["rows"]):
                raise ValueError("MTP step metadata requires explicit complete block-table geometry")
        elif operation == "prepare_inputs_padded":
            if shape["width"] != 1 or shape["source_rows"] != shape["rows"]:
                raise ValueError("MTP padded input preparation requires one output pair per request")
        if operation in ("cast_fp32", "prepare_next_padded", "prepare_inputs_padded", "step_metadata"):
            if shape["dtype_bytes"] != {"cast_fp32": 2, "prepare_next_padded": 4,
                    "prepare_inputs_padded": 4, "step_metadata": 8}[operation]:
                raise ValueError("MTP source preparation input storage width disagrees with its typed ports")
        if operation in ("cast_ids", "sum", "unary", "promote_subtract", "promote_add", "row_gather", "rejection", "scatter"):
            required_width = {"cast_ids": 8, "sum": 1, "unary": shape["dtype_bytes"],
                "promote_subtract": 4, "promote_add": 4, "row_gather": 4, "rejection": 4, "scatter": 4}[operation]
            if shape["dtype_bytes"] != required_width:
                raise ValueError("MTP eager operation input dtype disagrees with its source")
        if operation == "logical_and" and shape["dtype_bytes"] != 1:
            raise ValueError("MTP logical mask inputs must be boolean")
        if operation == "argmax" and shape["dtype_bytes"] not in (2, 4):
            raise ValueError("MTP argmax input must be BF16 or FP32")
    elif kind is KernelType.VECTOR and variant == "vllm_mtp_position_mask":
        mask_stages = {"vllm_0_11_0": ("compare", "fill"), "vllm_0_27_1": ("compare", "where")}
        if (normalized["model_execution_version"] not in mask_stages
                or normalized["stage"] not in mask_stages[normalized["model_execution_version"]]
                or type(normalized["masked_rows"]) is not int
                or not 0 <= normalized["masked_rows"] <= shape["rows"]
                or shape["element_count"] != shape["rows"] * shape["hidden"]
                or shape["dtype_bytes"] != (8 if normalized["stage"] == "compare" else 2)):
            raise ValueError("MTP mask requires its version-bound INT64 compare/BF16 fill or where source")
    elif kind is KernelType.VECTOR and variant == "vllm_logits_fp32_cast":
        if normalized["sampling_source"] not in ("vllm_0_30_plain_sampler_bf16", "vllm_0_11_plain_sampler_bf16", "vllm_0_24_plain_sampler_bf16", "vllm_0_18_plain_sampler_bf16", "vllm_0_30_plain_sampler_fp16", "vllm_0_11_plain_sampler_fp16", "vllm_0_27_1_plain_sampler_bf16", "sglang_0_5_19_logits_processor_bf16", "vllm_0_30_symbolic_mtp_eager"):
            raise ValueError("target logits cast requires an explicit plain sampler source")
        if "copy_input_contiguous" in normalized and type(normalized["copy_input_contiguous"]) is not bool:
            raise TypeError("logits Copy input contiguity must be boolean")
        if "copy_dispatch" in normalized:
            normalized["copy_dispatch"] = MappingProxyType(dict(normalized["copy_dispatch"]))
        if shape["element_count"] != shape["rows"] * shape["vocab"]:
            raise ValueError("target logits cast must cover complete vocabulary rows")
    elif kind is KernelType.VECTOR and variant == "vllm_plain_greedy_sample":
        if normalized["sampling_source"] not in ("vllm_0_30_plain_greedy_bf16", "vllm_0_11_plain_greedy_bf16", "vllm_0_24_plain_greedy_bf16", "vllm_0_18_plain_greedy_bf16", "vllm_0_30_plain_greedy_fp16", "vllm_0_11_plain_greedy_fp16", "vllm_0_27_1_plain_greedy_bf16", "sglang_0_5_19_plain_greedy_fp32"):
            raise ValueError("plain greedy sampling requires an explicit no-processor/no-logprobs source")
        if normalized["stage"] not in ("argmax", "aclnn_argmax_index_int64", "output_int32"):
            raise ValueError("plain greedy sampling requires an explicit source stage")
        if (normalized["stage"] == "aclnn_argmax_index_int64"
                and normalized["sampling_source"] != "vllm_0_18_plain_greedy_bf16"):
            raise ValueError("the aclnnArgMax index cast requires the Ascend vLLM 0.18 greedy sampler")
        if normalized["sampling_source"] == "sglang_0_5_19_plain_greedy_fp32" and normalized["stage"] != "argmax":
            raise ValueError("SGLang CUDA ordinary greedy returns INT64 argmax without an INT32 output cast")
        expected_elements = shape["rows"] * shape["vocab"] if normalized["stage"] == "argmax" else shape["rows"]
        if shape["rows"] <= 0 or not 0 < shape["vocab"] < 2**31 or shape["element_count"] != expected_elements:
            raise ValueError("plain greedy sampling requires complete vocabulary rows and INT32-safe IDs")
        source_properties = {"source_num_compute_units", "source_max_threads_per_unit"}
        if source_properties & set(normalized):
            if (not source_properties <= set(normalized) or normalized["stage"] != "argmax"
                    or normalized["sampling_source"] not in ("vllm_0_11_plain_greedy_bf16",
                        "vllm_0_30_plain_greedy_bf16", "vllm_0_30_plain_greedy_fp16")
                    or any(type(normalized[key]) is not int or normalized[key] <= 0 for key in source_properties)):
                raise ValueError("argmax source properties require a complete positive version-bound hardware contract")
    elif kind is KernelType.VECTOR and variant == "vllm_embedding_id_widen":
        if normalized["embedding_source"] not in ("vllm_0_30_unquantized_tp1", "vllm_0_11_unquantized_tp1", "vllm_0_18_unquantized_tp1", "vllm_0_24_unquantized_tp1"):
            raise ValueError("embedding ID widen requires the unquantized TP1 source")
        if shape["rows"] <= 0 or shape["element_count"] != shape["rows"]:
            raise ValueError("embedding ID widen requires one INT32 input ID per row")
        if "copy_input_contiguous" in normalized and (normalized["embedding_source"] != "vllm_0_30_unquantized_tp1"
                or normalized["copy_input_contiguous"] is not True):
            raise ValueError("contiguous ID widening requires its vLLM0.30 input view")
        if "copy_dispatch" in normalized:
            if normalized["embedding_source"] != "vllm_0_24_unquantized_tp1":
                raise ValueError("integer Copy dispatch requires its C500 vLLM 0.24 embedding source")
            normalized["copy_dispatch"] = MappingProxyType(dict(normalized["copy_dispatch"]))
    elif kind is KernelType.VECTOR and variant == "vllm_masked_embedding":
        if normalized["mask_program"] not in ("vllm_0_11", "vllm_0_24", "vllm_0_27_1", "vllm_0_30", "vllm_ascend_no_added_vocab"):
            raise ValueError("masked embedding requires its supported source mask program")
        for key in ("vocab_size", "tensor_parallel_size", "tensor_parallel_rank"):
            if type(normalized[key]) is not int:
                raise TypeError("masked embedding vocabulary and TP geometry must be integers")
        vocab, tp, rank = (normalized[key] for key in ("vocab_size", "tensor_parallel_size", "tensor_parallel_rank"))
        if not 0 < vocab < 2**31 or tp < 2 or not 0 <= rank < tp or (-(-vocab // 64) * 64) % tp:
            raise ValueError("masked embedding requires complete padded TP vocabulary shards")
        stage = normalized["stage"]
        if stage not in ("mask_ids", "mask_output"):
            raise ValueError("masked embedding requires an explicit source stage")
        expected = shape["rows"] if stage == "mask_ids" else shape["rows"] * shape["hidden"]
        if shape["rows"] <= 0 or shape["hidden"] <= 0 or shape["element_count"] != expected:
            raise ValueError("masked embedding source stage geometry disagrees")
    elif kind is KernelType.VECTOR and variant == "vllm_logits_row_select":
        if "disable_index_broadcast" in normalized:
            if type(normalized["disable_index_broadcast"]) is not bool:
                raise TypeError("index broadcast flag must be boolean")
            if normalized["model_execution_version"] != "vllm_0_24_0":
                raise ValueError("index broadcast dispatch requires its C5000.24 source")
        if normalized["model_execution_version"] not in ("vllm_0_30_0", "vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_27_1"):
            raise ValueError("target logits row selection requires explicit vLLM source")
        if (normalized["model_execution_version"] == "vllm_0_27_1"
                and normalized["index_source"] != "query_start_loc_int32"):
            raise ValueError("target logits row selection at0.27.1 requires ordinary INT32 query indices")
        if normalized["index_source"] not in (
                "query_start_loc_int32", "query_start_loc_int32_to_int64",
                "spec_decode_metadata_int64", "unbound_spec_metadata", "dummy_logit_indices_int64"):
            raise ValueError("target logits row selection requires a declared index source")
        if (normalized["index_source"] == "query_start_loc_int32_to_int64"
                and normalized["model_execution_version"] not in ("vllm_0_11_0", "vllm_0_24_0")
                and not (normalized["model_execution_version"] == "vllm_0_30_0"
                    and ("torch213_index_aligned" in normalized or "mathematical_program" in normalized))):
            raise ValueError("materialized query index conversion requires a versioned long-index producer")
        indices = normalized["selected_indices"]
        if not isinstance(indices, (tuple, list)) or len(indices) != shape["rows"]:
            raise ValueError("target logits row selection requires one index per logit row")
        if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
            raise TypeError("target logits row selection requires integer indices")
        if (shape["element_count"] != shape["rows"] * shape["hidden"]
                or any(not 0 <= index < shape["source_rows"] for index in indices)
                or any(left >= right for left, right in zip(indices, indices[1:]))):
            raise ValueError("target logits row selection must cover increasing in-bounds complete rows")
        normalized["selected_indices"] = tuple(indices)
    elif kind is KernelType.VECTOR and variant == "vocab_parallel_embedding":
        for name in ("vocab_size", "tensor_parallel_size", "tensor_parallel_rank"):
            if isinstance(normalized[name], bool) or not isinstance(normalized[name], int):
                raise TypeError(f"vocab embedding {name} must be integer")
        owned_rows = normalized["owned_token_rows"]
        if owned_rows is not None and (type(owned_rows) is not int or not 0 <= owned_rows <= shape["rows"]):
            raise ValueError("vocab embedding owned_token_rows must be an integer within scheduled rows")
        if (normalized["vocab_size"] <= 0 or normalized["tensor_parallel_size"] <= 1
                or not 0 <= normalized["tensor_parallel_rank"] < normalized["tensor_parallel_size"]):
            raise ValueError("vocab embedding requires a valid TP shard")
        if (-(-normalized["vocab_size"] // 64) * 64) % normalized["tensor_parallel_size"]:
            raise ValueError("vocab embedding padded vocabulary must divide evenly over TP")
        shard_rows = (-(-normalized["vocab_size"] // 64) * 64) // normalized["tensor_parallel_size"]
        if normalized["tensor_parallel_rank"] * shard_rows >= normalized["vocab_size"] and owned_rows not in (None, 0):
            raise ValueError("vocab embedding empty shard cannot own scheduled rows")
        source_fields = {"embedding_allocator_model", "embedding_sms", "source_owned_row_mask"}
        if "retained_weight_read_upper_bound" in normalized and (
                normalized["retained_weight_read_upper_bound"] is not True or owned_rows is not None
                or shape["input_id_bytes"] != 4
                or source_fields & normalized.keys()):
            raise ValueError("retained embedding weight bound requires unknown ownership and an unbound int32 CUDA launch")
        if source_fields & normalized.keys():
            if (not source_fields.issubset(normalized) or normalized["embedding_allocator_model"] != "native_cuda_zero_offset_reference"
                    or type(normalized["embedding_sms"]) is not int or normalized["embedding_sms"] <= 0
                    or shape["input_id_bytes"] != 4 or shape["hidden"] % 32 or "packed_weight_storage" in normalized):
                raise ValueError("fused vocab embedding requires ordinary aligned 16-bit CUDA weight/output rows")
            mask = normalized["source_owned_row_mask"]
            if ((mask is None) != (owned_rows is None) or mask is not None and (not isinstance(mask, (tuple, list))
                    or len(mask) != shape["rows"] or any(type(v) is not bool for v in mask) or sum(mask) != owned_rows)):
                raise ValueError("fused embedding ownership mask must agree with known row count")
            if "embedding_distinct_rows" in normalized:
                unique = normalized["embedding_distinct_rows"]
                local_vocab = max(0, min(shard_rows, normalized["vocab_size"] - normalized["tensor_parallel_rank"] * shard_rows))
                if (type(unique) is not int or owned_rows is None
                        or not int(owned_rows > 0) <= unique <= min(local_vocab, owned_rows)):
                    raise ValueError("TP embedding distinct rows must agree with known rank-local ownership")
            if mask is not None:
                normalized["source_owned_row_mask"] = tuple(mask)
        if (shape["input_id_bytes"] not in (4, 8)
                or shape["element_count"] != shape["rows"] * shape["hidden"]):
            raise ValueError("vocab embedding requires INT32 ids and complete output rows")
    elif kind is KernelType.VECTOR and variant in ("dsv32_moe_route", "kimi_moe_route", "kimi_k3_moe_route"):
        expected_experts, expected_topk, source_model = {
            "dsv32_moe_route": (256, 8, "GLM V32"),
            "kimi_moe_route": (384, 8, "Kimi"),
            "kimi_k3_moe_route": (896, 16, "Kimi K3"),
        }[variant]
        if (shape["experts"] != expected_experts or shape["topk"] != expected_topk or shape["rows"] <= 0
                or shape["element_count"] != shape["rows"] * shape["experts"]
                or normalized["expert_id_selection"] != "score_topk"
                or normalized["score_function"] != "sigmoid"
                or type(normalized["expert_group_count"]) is not int
                or type(normalized["topk_group_count"]) is not int
                or normalized["expert_group_count"] != 1
                or normalized["topk_group_count"] != 1
                or normalized["normalize_topk_probability"] is not True):
            raise ValueError(f"{source_model} route requires normalized biased sigmoid top{expected_topk} with one group")
        scale = normalized["routed_scaling_factor"]
        if (isinstance(scale, bool) or not isinstance(scale, (int, float))
                or not math.isfinite(scale) or scale <= 0):
            raise ValueError(f"{source_model} route scale must be finite positive")
        if variant == "kimi_k3_moe_route" and scale != 1.0:
            raise ValueError("K3 source route requires its configured scale1")
        if variant in ("dsv32_moe_route", "kimi_moe_route") and normalized["mathematical_program"] not in (
                None, "biased_sigmoid_topk_flops_bytes_v1"):
            raise ValueError("grouped routing requires its declared mathematical program")
    elif kind is KernelType.VECTOR and variant == "dsv4_moe_route":
        if (shape["experts"] not in (256, 384) or shape["topk"] != 6
                or shape["rows"] <= 0
                or shape["element_count"] != shape["rows"] * shape["experts"]):
            raise ValueError("V4 route requires full logits rows, 256/384 experts and top6")
        if normalized["expert_id_selection"] not in ("hash_table", "score_topk"):
            raise ValueError("V4 route requires hash_table or score_topk ID selection")
        source = normalized["routing_source"]
        if source not in (None, "vllm_0_30_triton_top6_pure_text",
                          "vllm_0_30_cuda_hash_top6_pure_text"):
            raise ValueError("unsupported V4 routing_source")
        if source == "vllm_0_30_triton_top6_pure_text" and normalized["expert_id_selection"] != "score_topk":
            raise ValueError("V4 Triton routing source excludes hash routing")
        if source == "vllm_0_30_cuda_hash_top6_pure_text" and normalized["expert_id_selection"] != "hash_table":
            raise ValueError("V4 CUDA hash routing source requires hash_table selection")
        scale = normalized["routed_scaling_factor"]
        if (isinstance(scale, bool) or not isinstance(scale, (int, float))
                or not math.isfinite(scale) or scale <= 0):
            raise ValueError("V4 route scale must be finite positive")
    elif kind is KernelType.VECTOR and variant == "dsv4_indexer_q_rope_quant":
        if (shape["head_dim"] != 128 or shape["rope_dim"] != 64
                or shape["element_count"] != shape["seq_len"] * shape["num_query_heads"] * shape["head_dim"]):
            raise ValueError("V4 indexer Q requires full 128-wide heads with 64 trailing rotary dimensions")
    elif kind is KernelType.VECTOR and variant == "dsv4_inv_rope_fp8_quant":
        # DeepSeek-V4 fused inverse-RoPE + FP8 quantisation feeding the wo_a
        # einsum (deepseek_v4 common/ops/fused_inv_rope_fp8_quant.py): BF16
        # attention output in, e4m3 values plus one FP32 scale per
        # quant_group_size elements out.
        group_size = normalized["quant_group_size"]
        if (isinstance(group_size, bool) or not isinstance(group_size, int)
                or group_size <= 0):
            raise ValueError(
                "VECTOR/dsv4_inv_rope_fp8_quant quant_group_size must be a "
                "positive integer")
        if shape["head_dim"] % group_size:
            raise ValueError(
                "VECTOR/dsv4_inv_rope_fp8_quant quant_group_size must "
                "divide head_dim")
        if not 0 < shape["rope_dim"] <= shape["head_dim"] or shape["rope_dim"] % 2:
            raise ValueError(
                "VECTOR/dsv4_inv_rope_fp8_quant rope_dim must be positive "
                "even and no larger than head_dim")
        expected_elements = (
            shape["seq_len"] * shape["num_query_heads"] * shape["head_dim"])
        if shape["element_count"] != expected_elements:
            raise ValueError(
                "VECTOR/dsv4_inv_rope_fp8_quant element_count disagrees "
                "with head geometry")
    elif kind is KernelType.VECTOR and variant == "rope":
        for name in ("is_neox", "key_present"):
            if not isinstance(normalized[name], bool):
                raise ValueError(f"VECTOR/rope {name} must be boolean")
    elif kind is KernelType.VECTOR and variant in ("dsv32_fused_norm_rope", "dsv32_fused_q"):
        if not isinstance(normalized["has_indexer"], bool):
            raise TypeError("V32 target fusion has_indexer must be boolean")
        if normalized["index_rope_interleave"] is not True:
            raise ValueError("bound GLM V32 target fusion requires interleaved index RoPE")
        if variant == "dsv32_fused_norm_rope":
            if normalized["mla_cache_dtype"] not in ("bf16", "fp8_ds_mla") or normalized["cache_slot_scope"] not in (
                    "all_rows_valid_slots_projection", "outputs_only_no_cache_slots", "no_metadata_no_cache_slots"):
                raise ValueError("V32 norm/cache fusion requires its explicit BF16 cache/metadata scope")
            if "valid_cache_rows" in normalized:
                valid_cache_rows = normalized["valid_cache_rows"]
                if (normalized["mla_cache_dtype"] != "fp8_ds_mla"
                        or normalized["cache_slot_scope"] != "all_rows_valid_slots_projection"
                        or type(valid_cache_rows) is not int or not 0 <= valid_cache_rows < shape["rows"]):
                    raise ValueError("V32 padded slots require the FP8 MLA cache and an explicit active prefix")
            if normalized["cache_slot_scope"] == "no_metadata_no_cache_slots":
                valid_fill = ((type(normalized["topk_active_fill"]) is int and normalized["topk_active_fill"] == -1)
                    if normalized["has_indexer"] else normalized["topk_active_fill"] is None)
                if (normalized["source_no_attention_metadata"] is not True
                        or normalized["index_k_output_present"] is not False or not valid_fill):
                    raise ValueError("V32 metadata=None requires absent cache/index-K output and its actual active TopK fill")
        elif normalized["quantize_mqa"] is not False:
            raise ValueError("V32 fused Q supports the explicit unquantized BF16 MQA path")
        if (shape["dtype_bytes"], shape["position_bytes"], shape["rope_cache_bytes"]) != (2, 8, 2):
            raise ValueError("V32 target fusion requires BF16 tensors/cache and int64 positions")
        if shape["rope_dim"] != 64 or shape["index_dim"] != 128:
            raise ValueError("V32 target fusion supports the bound GLM 64-rope/128-index geometry")
        if variant == "dsv32_fused_norm_rope":
            if shape["slot_bytes"] != 8 or shape["index_affine_bytes"] != 4:
                raise ValueError("V32 norm/cache fusion requires int64 slots and FP32 index affine")
        elif shape["index_weight_bytes"] != 2 or shape["q_scale_bytes"] != 4:
            raise ValueError("V32 fused Q requires BF16 index input weights and FP32 Q scale")
    elif kind is KernelType.VECTOR and variant == "dsv32_embed_norm":
        if shape["dtype_bytes"] != 2 or shape["input_id_bytes"] != 4:
            raise ValueError("V32 target embedding norm requires BF16 and INT32 ids")
    elif kind is KernelType.VECTOR and variant == "dsv4_mtp_input_norm":
        if shape["dtype_bytes"] != 2 or shape["position_bytes"] != 8 or shape["hc_mult"] != 4:
            raise ValueError("V4 MTP input norm requires BF16 four-stream hidden and INT64 positions")
    elif kind is KernelType.VECTOR and variant in ("dsv32_eh_norm", "dsv32_embed_eh_norm"):
        if shape["dtype_bytes"] != 2 or shape["position_bytes"] != 8:
            raise ValueError("V32 MTP input norm requires BF16 and int64 positions")
        if variant == "dsv32_embed_eh_norm" and shape["input_id_bytes"] != 4:
            raise ValueError("V32 fused embedding requires int32 token ids")
    elif kind is KernelType.VECTOR and variant in (
            "mhc_pre", "mhc_post_pre", "mhc_prenorm", "mhc_prenorm_broadcast", "mhc_post_prenorm",
            "mhc_pre_norm", "mhc_pre_norm_broadcast", "mhc_post", "hc_head"):
        # DeepSeek-V4 hyper-connection streams: one (tokens, hc_mult, hidden)
        # BF16 state per layer (deepseek_v4/nvidia/model.py:1131-1353).
        stream = shape["hc_mult"] * shape["hidden"]
        if shape["dtype_bytes"] != 2:
            raise ValueError("mHC requires BF16 residuals")
        if shape["element_count"] % stream:
            raise ValueError(
                f"VECTOR/{variant} element_count must be an integral "
                "number of (hc_mult, hidden) stream elements")
    elif kind is KernelType.VECTOR and variant in (
            "elementwise", "elementwise_pytorch_vec4"):
        for name in ("reads", "writes"):
            if isinstance(normalized[name], bool) or not isinstance(
                    normalized[name], int):
                raise TypeError(f"VECTOR {name} must be an integer")
        if normalized["reads"] < 0 or normalized["writes"] < 0:
            raise ValueError("VECTOR reads/writes cannot be negative")
        operation = normalized["operation"]
        if not isinstance(operation, str) or not operation.strip():
            raise TypeError(
                "VECTOR/elementwise operation must be a non-empty string")
        operation = operation.strip().lower()
        expected_io = {
            "add": (2, 1),
            "mul": (2, 1),
            "div": (2, 1),
            # One tensor operand and a Python scalar (x + c, x * c, cumsum).
            "unary": (1, 1),
            # BF16 logits materialized as FP32 (sglang logits_processor).
            "cast_bf16_float32": (1, 1),
            "cast_int32_int64": (1, 1),
            "copy": (1, 1),
            "fill": (0, 1),
            "read": (1, 0),
            "notequal_int32_bool": (1, 1),
            "cast_bool_bf16": (1, 1),
        }
        if operation not in expected_io:
            raise ValueError(
                "VECTOR/elementwise operation must be one of "
                f"{sorted(expected_io)}, got {operation!r}")
        expected_reads, expected_writes = expected_io[operation]
        if (normalized["reads"], normalized["writes"]) != (
                expected_reads, expected_writes):
            raise ValueError(
                "VECTOR/elementwise reads/writes disagree with operation "
                f"{operation!r}: expected="
                f"({expected_reads}, {expected_writes}), actual="
                f"({normalized['reads']}, {normalized['writes']})")
        normalized["operation"] = operation
        if CANN_ROTARY_MUL_HEAD_ATTRIBUTE in normalized:
            heads = normalized[CANN_ROTARY_MUL_HEAD_ATTRIBUTE]
            if (operation != "mul" or compute_dtype != "bf16" or type(heads) is not int
                    or heads not in (8, 32) or shape["element_count"] % (heads * 64)):
                raise ValueError("CANN rotary Mul requires whole BF16 head-broadcast rows")
        if operation == "cast_int32_int64":
            if (compute_dtype != "int32" or ("tensor_iterator_source" in normalized
                    and normalized["tensor_iterator_source"] not in ("pytorch_2_8_sm80", "pytorch_2_8_sm90", "pytorch_2_13_sm90", "aten_advanced_indexing_long", "aten_int32_to_int64", "pytorch_2_4_maca_3_7_2"))):
                raise ValueError("INT32-to-INT64 cast requires its explicit Torch source or logical ATen source")
            if "copy_dispatch" in normalized:
                if "tensor_iterator_source" not in normalized or normalized["tensor_iterator_source"] != "pytorch_2_4_maca_3_7_2":
                    raise ValueError("integer Copy dispatch requires its C500 Torch source")
                normalized["copy_dispatch"] = MappingProxyType(dict(normalized["copy_dispatch"]))
        elif "tensor_iterator_source" in normalized:
            raise ValueError("tensor_iterator_source is only supported for the bound INT32-to-INT64 cast")
        elif "copy_dispatch" in normalized:
            raise ValueError("integer Copy dispatch is only supported for INT32-to-INT64 cast")
    elif kind is KernelType.VECTOR and variant in (
            "moe_silu", "moe_mul", "moe_sum", "moe_reduce"):
        work_fraction = normalized["work_fraction"]
        if (isinstance(work_fraction, bool)
                or not isinstance(work_fraction, (int, float))):
            raise TypeError(
                f"VECTOR/{variant} work_fraction must be numeric")
        work_fraction = float(work_fraction)
        if not math.isfinite(work_fraction) or not 0 < work_fraction <= 1:
            raise ValueError(
                f"VECTOR/{variant} work_fraction must be finite and in "
                "(0, 1]")
        normalized["work_fraction"] = work_fraction
    elif kind is KernelType.VECTOR and variant == "moe_fill":
        fill_role = normalized["fill_role"]
        if not isinstance(fill_role, str) or not fill_role.strip():
            raise TypeError("VECTOR/moe_fill fill_role must be a non-empty string")
        fill_role = fill_role.strip().lower()
        valid_fill_roles = set(MOE_FILL_ROLES)
        if fill_role not in valid_fill_roles:
            raise ValueError(
                "VECTOR/moe_fill fill_role must be one of "
                f"{sorted(valid_fill_roles)}, got {fill_role!r}")
        normalized["fill_role"] = fill_role
    elif kind is KernelType.VECTOR and variant == "moe_cast":
        cast_role = normalized["cast_role"]
        if not isinstance(cast_role, str) or not cast_role.strip():
            raise TypeError(
                "VECTOR/moe_cast cast_role must be a non-empty string")
        cast_role = cast_role.strip().lower()
        valid_cast_roles = set(MOE_CAST_ROLES)
        if cast_role not in valid_cast_roles:
            raise ValueError(
                "VECTOR/moe_cast cast_role must be one of "
                f"{sorted(valid_cast_roles)}, got {cast_role!r}")
        if cast_role == "finalize_weights" and compute_dtype != "bf16":
            raise ValueError("finalize_weights Cast requires the Ascend BF16 finalizer")
        normalized["cast_role"] = cast_role
    elif kind is KernelType.VECTOR and variant == "reduce":
        if (isinstance(normalized["reduction_factor"], bool)
                or not isinstance(normalized["reduction_factor"], int)):
            raise TypeError("VECTOR reduction_factor must be an integer")
        if normalized["reduction_factor"] <= 0:
            raise ValueError("VECTOR reduction_factor must be positive")
    elif kind is KernelType.VECTOR and variant == "gather":
        for name in ("gather_factor", "index_count", "index_bytes"):
            if isinstance(normalized[name], bool) or not isinstance(
                    normalized[name], int):
                raise TypeError(f"VECTOR {name} must be an integer")
        for name in ("gather_factor", "index_bytes"):
            if normalized[name] <= 0:
                raise ValueError(f"VECTOR {name} must be positive")
        if normalized["index_count"] < 0:
            raise ValueError("VECTOR index_count cannot be negative")
        if not isinstance(normalized["scattered"], bool):
            raise ValueError("VECTOR scattered must be boolean")
        if not isinstance(normalized["materialized_output"], bool):
            raise TypeError("VECTOR gather materialized_output must be boolean")
        if "torch213_embedding_sms" in normalized:
            if (type(normalized["torch213_embedding_sms"]) is not int or normalized["torch213_embedding_sms"] <= 0
                    or compute_dtype not in ("bf16", "fp16") or not normalized["scattered"] or normalized["index_count"] != shape["rows"]
                    or normalized["gather_factor"] != 1 or not normalized["materialized_output"] or normalized["index_bytes"] != 8
                    or shape["hidden"] % 128 or shape["source_rows"] <= 0 or shape["element_count"] != shape["rows"] * shape["hidden"]
                    or {"index_select_source", "materialization_source", "mathematical_program", "mla_q_concat_views",
                        "torch213_copy_views"} & normalized.keys()):
                raise ValueError("Torch embedding gather requires whole aligned 16-bit row stripes and Long IDs")
        if "deepgemm_scale_alignment" in normalized:
            if (normalized["deepgemm_scale_alignment"] is not True or compute_dtype != "fp32"
                    or not normalized["materialized_output"] or normalized["scattered"] or normalized["index_count"] != 0
                    or normalized["gather_factor"] != 1 or normalized["index_bytes"] != 4
                    or not {"rows", "hidden"}.issubset(shape) or shape["element_count"] != shape["rows"] * shape["hidden"]
                    or optional.intersection(normalized) - {"deepgemm_scale_alignment", "materialized_output"}):
                raise ValueError("DeepGEMM scale alignment requires its FP32 row/group copy")
        if "mla_context_page_tokens" in normalized or "k3_context_key_heads" in normalized:
            if (normalized["gather_factor"] != 1 or normalized["index_count"] != 0 or normalized["scattered"]
                    or not normalized["materialized_output"] or normalized["index_bytes"] != 8):
                raise ValueError("MLA context gather materializes whole cache rows without a tensor index operand")
            if "mla_context_lengths" in normalized and isinstance(normalized["mla_context_lengths"], list):
                normalized["mla_context_lengths"] = tuple(normalized["mla_context_lengths"])
        if "torch213_copy_views" in normalized:
            if (normalized["scattered"] or normalized["index_count"] != 0 or normalized["gather_factor"] != 1
                    or not normalized["materialized_output"] or {"index_select_source", "materialization_source",
                        "mathematical_program", "mla_q_concat_views"} & normalized.keys()):
                raise ValueError("Torch copy requires a materialized payload with no indices")
            views = normalized["torch213_copy_views"]
            if not isinstance(views, (tuple, list)) or len(views) != 5:
                raise ValueError("Torch copy requires its two complete views")
            normalized["torch213_copy_views"] = tuple(tuple(v) if isinstance(v, list) else v for v in views)
        for key in ("torch213_mla_cat_views", "torch213_cat_views"):
            if key in normalized:
                views = normalized[key]
                if not isinstance(views, (tuple, list)) or any(not isinstance(v, (tuple, list)) for v in views):
                    raise ValueError("Torch2.13 cat requires the input and output views")
                normalized[key] = tuple(map(tuple, views))
        if "mla_q_concat_views" in normalized:
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.glm_sparse import normalize_mla_q_concat_views
            normalized["mla_q_concat_views"] = normalize_mla_q_concat_views(shape, compute_dtype, normalized)
        if "materialization_source" in normalized:
            source = normalized["materialization_source"]
            if (source not in ("pytorch_2_4_maca_cat_last_dim", "pytorch_2_4_maca_index_select")
                    or compute_dtype != "bf16" or normalized["gather_factor"] != 1
                    or normalized["index_bytes"] != 8 or not normalized["materialized_output"]
                    or "index_select_source" in normalized or "mathematical_program" in normalized
                    or not {"rows", "hidden"}.issubset(shape)
                    or shape["element_count"] != shape["rows"] * shape["hidden"]):
                raise ValueError("Maca materialized gather requires its typed BF16 source")
            if source == "pytorch_2_4_maca_cat_last_dim":
                if normalized["scattered"] or normalized["index_count"] != 0:
                    raise ValueError("Maca cat requires no indices")
            elif (not normalized["scattered"] or normalized["index_count"] != shape["rows"]
                    or "source_rows" not in shape):
                raise ValueError("Maca index_select requires its contiguous source extent and INT64 indices")
        if "index_select_source" in normalized:
            if (normalized["index_select_source"] != "vllm_0_11_embedding" or compute_dtype not in ("bf16", "fp16")
                    or not normalized["scattered"] or normalized["gather_factor"] != 1 or normalized["index_bytes"] != 8
                    or normalized["materialized_output"] is not True
                    or not {"rows", "hidden", "source_rows"}.issubset(shape)
                    or normalized["index_count"] != shape["rows"]
                    or shape["element_count"] != shape["rows"] * shape["hidden"]
                    or "mathematical_program" in normalized):
                raise ValueError("embedding index_select requires its typed 16-bit/INT64 materialization")
        if "mathematical_program" in normalized:
            if normalized["mathematical_program"] == "v41_device_engram_lookup_v1":
                if (compute_dtype != "bf16" or normalized["gather_factor"] != 1
                        or not normalized["materialized_output"] or normalized["index_bytes"] != 4
                        or not normalized["scattered"] or "rows" not in shape or "hidden" not in shape
                        or normalized["index_count"] != shape["rows"] or shape["hidden"] != 256
                        or shape["element_count"] != 256 * shape["rows"]):
                    raise ValueError("Device Engram requires 256 values and one INT32 index per packed record")
            elif normalized["mathematical_program"] == "materialized_bf16_gather_bytes_v1":
                if (compute_dtype != "bf16" or normalized["gather_factor"] != 1
                        or not normalized["materialized_output"] or normalized["index_bytes"] != 4):
                    raise ValueError("logical BF16 gather requires materialized rows with explicit INT32 indices")
            elif normalized["mathematical_program"] == "materialized_fp32_copy_bytes_v1":
                if (compute_dtype != "fp32" or normalized["gather_factor"] != 1
                        or normalized["index_count"] != 0 or normalized["scattered"]
                        or not normalized["materialized_output"]):
                    raise ValueError("logical FP32 copy requires an unindexed materialized one-to-one copy")
            elif (normalized["mathematical_program"] not in (
                    "dense_fp16_source_flops_bytes_v1", "dense_bf16_source_flops_bytes_v1")
                    or compute_dtype != {"dense_fp16_source_flops_bytes_v1": "fp16",
                        "dense_bf16_source_flops_bytes_v1": "bf16"}[normalized["mathematical_program"]]
                    or normalized["gather_factor"] != 1
                    or normalized["index_bytes"] != 8 or not normalized["materialized_output"]
                    or "rows" not in shape
                    or normalized["index_count"] not in (0, shape["rows"])):
                raise ValueError("dense FP16 gather requires one-to-one materialized source rows and explicit INT64 indices")
    elif kind is KernelType.VECTOR and variant == "fp8_group_quant":
        group_size = normalized["group_size"]
        if isinstance(group_size, bool) or not isinstance(group_size, int):
            raise TypeError("VECTOR/fp8_group_quant group_size must be an integer")
        if group_size <= 0 or shape["element_count"] % group_size:
            raise ValueError(
                "VECTOR/fp8_group_quant needs whole quantisation groups")
        source_program = normalized["source_program"]
        if source_program not in (None, *FP8_GROUP_QUANT_PROGRAMS, "kimi_k31_fused_q_quant_weight_fold"):
            raise ValueError("unknown FP8 group quantization source program")
        if source_program is not None:
            groups = (32, 64) if source_program == REFINED_FP8_MOE_QUANT else (128,)
            if (group_size not in groups or compute_dtype != "bf16" or "rows" not in shape or "columns" not in shape
                    or shape["columns"] % group_size or shape["rows"] * shape["columns"] != shape["element_count"]):
                sizes = "32- or 64-value" if source_program == REFINED_FP8_MOE_QUANT else "128-value"
                raise ValueError(f"FP8 source requires BF16 full row-major {sizes} groups")
    elif kind is KernelType.VECTOR and variant == "gemm_reduce":
        split_k = normalized["split_k"]
        if isinstance(split_k, bool) or not isinstance(split_k, int):
            raise TypeError("VECTOR/gemm_reduce split_k must be an integer")
        if split_k <= 1:
            raise ValueError("VECTOR/gemm_reduce split_k must exceed one")
    return normalized


def _validate_compute_dtype_contract(
    kind: KernelType,
    variant: str,
    dtype: str,
    shape: Mapping[str, int],
    attributes: Mapping[str, Any],
) -> None:
    if variant == "projected_attention_path":
        # This source program owns mixed operand dtypes in its stage ledger;
        # indexer contracts retain INT32 result type, other stages BF16.
        expected = "int32" if kind is KernelType.SPARSE_ATTN_INDEXER else "bf16"
        if dtype != expected:
            raise ValueError("projected Attention dtype disagrees with its stage kind")
        return
    if kind is KernelType.GEMM and variant == "kimi_k3_nope_bmm":
        if dtype != "bf16":
            raise ValueError("K3 NoPE BMM requires BF16 input, weight and output storage")
    elif kind is KernelType.VECTOR and variant == "dsv4_short_context_topk":
        if dtype != "int32":
            raise ValueError("V4 short-context fill requires INT32 output")
    elif kind is KernelType.VECTOR and variant == "vllm_plain_greedy_sample":
        expected = {"argmax": "fp32", "aclnn_argmax_index_int64": "int32", "output_int32": "int64"}[attributes["stage"]]
        if dtype != expected:
            raise ValueError(f"plain greedy sampling {attributes['stage']} requires {expected} input storage")
    elif kind is KernelType.VECTOR and variant == "vllm_embedding_id_widen":
        if dtype != "int32":
            raise ValueError("embedding ID widen requires INT32 input and INT64 output")
    elif kind is KernelType.VECTOR and variant == "vllm_masked_embedding":
        allowed = ("int32",) if attributes["stage"] == "mask_ids" else ("bf16", "fp16")
        if dtype not in allowed:
            raise ValueError("masked embedding requires INT32 IDs or BF16/FP16 output")
    elif kind is KernelType.VECTOR and variant in ("dsv4_moe_route", "dsv32_moe_route", "kimi_k3_moe_route"):
        if dtype != "fp32":
            raise ValueError("K3 route requires FP32 logits" if variant == "kimi_k3_moe_route"
                             else "V4 route requires FP32 logits")
    elif kind is KernelType.VECTOR and variant in ("dsv32_draft_id_cast", "dsv32_draft_token_stack"):
        if dtype != "int64":
            raise ValueError("draft ID cast/stack requires INT64 input")
    elif kind is KernelType.VECTOR and variant in (
            "dsv32_draft_id_scatter", "dsv32_draft_prepare_next_ids", "dsv32_draft_prepare_sample_indices", "dsv32_draft_seq_rollback"):
        if dtype != "int32":
            raise ValueError(f"VECTOR/{variant} requires INT32 input and output")
    elif kind is KernelType.VECTOR and variant == "dsv32_draft_step_metadata":
        if dtype != "int64":
            raise ValueError("draft step metadata requires INT64 position storage")
    elif kind is KernelType.VECTOR and variant in ("dsv32_draft_row_select", "dsv32_draft_buffer_copy"):
        expected = (("int64" if attributes["selection_role"] == "positions" else
                     "int32" if attributes["selection_role"] == "topk_indices" else "bf16")
                    if variant == "dsv32_draft_row_select" else
                    ("int32" if attributes["copy_role"] in ("input_ids", "topk_indices", "target_token_ids_shift") else
                     "int64" if attributes["copy_role"] in ("positions", "slot_mapping") else "bf16"))
        if dtype != expected:
            raise ValueError(f"draft source role requires {expected} storage")
    elif kind is KernelType.VECTOR and variant == "vllm_attention_state_merge":
        if dtype not in ("bf16", "fp16"):
            raise ValueError("attention state merge requires BF16 or FP16 partial outputs and FP32 LSE")
        if "cuda_merge_views" in attributes and dtype != "bf16":
            raise ValueError("the packed CUDA attention state merge requires BF16 partial outputs")
    elif kind is KernelType.VECTOR and variant == "kimi_moe_route":
        if dtype != "bf16":
            raise ValueError("Kimi source routing requires BF16 logits")
    elif kind is KernelType.VECTOR and variant == "vllm_rejection_logits_materialize":
        expected = "fp32" if attributes["materialization_stage"] == "target_clone" else "bf16"
        if dtype != expected:
            raise ValueError(f"rejection materialization requires {expected} input storage")
    elif kind is KernelType.VECTOR and variant in K3_NOPE_VARIANTS:
        expected_dtype = ("fp32" if variant == "kimi_k3_nope_context" and attributes["stage"] == "context_lse_copy" else "bf16")
        if dtype != expected_dtype:
            raise ValueError("K3 NoPE prefill requires BF16 activation/cache storage")
    elif kind is KernelType.VECTOR and variant in ("kimi_k3_kda_prefill", "kimi_k3_kda_mixed", "kimi_k3_kda_context_prefill"):
        if dtype != "bf16":
            raise ValueError("K3 KDA prefill requires BF16 activations/conv state and FP32 recurrent state")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_kda_decode":
        if dtype != "bf16":
            raise ValueError("K3 KDA decode requires BF16 activations/conv state and FP32 recurrent state")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_situ":
        if dtype != "bf16":
            raise ValueError("K3 SiTU requires BF16 storage and FP32 arithmetic")
    elif kind is KernelType.VECTOR and variant == "kimi_k3_attn_res":
        if dtype != "bf16":
            raise ValueError("K3 attention residual requires BF16 storage and FP32 arithmetic")
    elif kind is KernelType.VECTOR and variant == "vllm_logits_gather_reorder":
        if dtype not in ("bf16", "fp16"):
            raise ValueError("logits gather reorder requires BF16 or FP16 input and output")
    elif kind is KernelType.VECTOR and variant == "vllm_logits_fp32_cast":
        expected = "fp16" if attributes["sampling_source"] in (
            "vllm_0_30_plain_sampler_fp16", "vllm_0_11_plain_sampler_fp16") else "bf16"
        if dtype != expected:
            raise ValueError(f"target logits cast requires {expected.upper()} input and FP32 output")
    elif kind is KernelType.VECTOR and variant in ("vocab_parallel_embedding", "vllm_logits_row_select"):
        if dtype not in ("bf16", "fp16"):
            raise ValueError(f"VECTOR/{variant} requires BF16 or FP16 dtype")
    elif kind is KernelType.VECTOR and variant == "dsv4_indexer_q_rope_quant":
        if dtype != "bf16":
            raise ValueError("V4 indexer Q requires BF16 input and separate FP8 output")
    elif kind is KernelType.VECTOR and variant == "dsv4_inv_rope_fp8_quant":
        if dtype not in ("fp8", "bf16"):
            raise ValueError("V4 inverse RoPE requires FP8 or BF16 output storage")
    elif kind is KernelType.VECTOR and variant in (
            "dsv32_fused_norm_rope", "dsv32_fused_q", "dsv4_q_kv_rmsnorm", "dsv4_mtp_input_norm", "dsv32_eh_norm", "dsv32_embed_eh_norm", "dsv32_embed_norm", "dsv32_draft_argmax", "mhc_prenorm", "mhc_prenorm_broadcast",
            "mhc_post_prenorm", "mhc_pre_norm", "mhc_pre_norm_broadcast",
            "mhc_post", "hc_head"):
        if dtype != "bf16":
            raise ValueError(f"VECTOR/{variant} requires BF16 dtype")
    elif kind is KernelType.SPARSE_ATTN_INDEXER:
        if dtype != "int32":
            raise ValueError("SPARSE_ATTN_INDEXER requires int32 output dtype")
        if (variant != "dsa_index_reuse"
                and shape["topk"] > attributes["topk_capacity"]):
            raise ValueError(
                "SPARSE_ATTN_INDEXER topk cannot exceed topk_capacity")
    elif kind is KernelType.SPARSE_ATTN:
        if dtype not in ("bf16", "fp16"):
            raise ValueError("SPARSE_ATTN requires BF16 or FP16 compute dtype")
    elif kind is KernelType.KV_CACHE:
        if variant == "dsa_fp8_index_cache":
            expected_dtype = "uint8"
        elif variant == "dsv4_compressed_state_cache":
            expected_dtype = "fp32" if attributes["finish_stage"] == "compress" else "uint8"
        elif variant == "dsv4_compressor_state_cache":
            expected_dtype = "fp32"
        elif variant == "mla_kv_cache":
            expected_dtype = "uint8" if "quantization" in attributes else "bf16"
        elif variant == "dsv4_qnorm_rope_kv_insert":
            expected_dtype = "bf16"
        elif variant == "paged_kv_cache":
            if dtype not in ("bf16", "fp16"):
                raise ValueError(
                    "KV_CACHE/paged_kv_cache requires BF16 or FP16 "
                    "dtype")
            expected_dtype = dtype
        else:
            raise AssertionError(
                f"unhandled KV_CACHE variant: {variant!r}")
        if dtype != expected_dtype:
            raise ValueError(
                f"KV_CACHE/{variant} requires {expected_dtype} dtype")
    elif kind is KernelType.FLASH_ATTN and variant in (
            "mla_prefill", "mla_decode", "mla_absorbed_prefill", "kimi_k3_nope_context_attention"):
        if dtype not in ("bf16", "fp16"):
            raise ValueError("MLA attention requires BF16 or FP16 dtype")
    elif kind is KernelType.FUSED_MOE and variant == "kimi_k3_marlin_experts":
        if dtype != "bf16":
            raise ValueError("K3 Marlin expert source requires BF16 activations and MXFP4 weights")
        if any(count > shape["tokens"] for count in attributes["tokens_per_expert"]):
            raise ValueError("K3 Marlin top-k selects distinct expert IDs per token")
    elif kind is KernelType.FUSED_MOE and variant == "routed_experts":
        if dtype not in ("bf16", "fp16"):
            raise ValueError("routed experts require BF16 or FP16 activations")
        routed_dtype = attributes["routed_weight_dtype"]
        if routed_dtype == "int4":
            group_size = attributes["weight_group_size"]
            for dimension in (shape["hidden"], shape["intermediate"]):
                if dimension % group_size:
                    raise ValueError(
                        "INT4 routed-expert group size must divide hidden and "
                        "intermediate dimensions")
        elif routed_dtype == "mxfp4":
            # DeepSeek-V4 experts: E2M1 values with one UE8M0 scale per 32
            # elements along K, Marlin-packed (vLLM 0.30
            # fused_moe/experts/marlin_moe.py fused_marlin_moe).
            if dtype != "bf16":
                raise ValueError("MXFP4 routed experts require BF16 activations")
            group_size = attributes["weight_group_size"]
            if group_size != 32:
                raise ValueError("MXFP4 routed experts require group size 32")
            for dimension in (shape["hidden"], shape["intermediate"]):
                if dimension % group_size:
                    raise ValueError(
                        "MXFP4 group size must divide hidden and intermediate")


def _normalize_launch_parameters(
        hardware_id: str,
        kind: KernelType,
        shape: Mapping[str, int],
        launch: LaunchConfig,
        attributes: Mapping[str, Any] | None = None,
) -> LaunchConfig:
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function

    graph_padding = (
        attributes is not None
        and "graph_logical_tokens" in attributes
        and attributes["graph_logical_tokens"]
        != attributes["graph_model_input_tokens"])
    observed_resource_bound = (launch.execution_variant, launch.algorithm) in (
        ("paged_kv_cache", "vllm_nhd_bf16_row_cache_copy"),
        ("elementwise", "observed_sm90_aten_vec8_binary:elementwise"),
        ("elementwise", "observed_torch213_sm90_full_vec8_binary"),
        ("elementwise", "observed_maca_aten_vec4_binary:elementwise"),
        ("silu", "observed_sm90_packed_bf16_silu:silu"),
        ("silu", "observed_cu129_sm90_packed_bf16_silu"),
        ("moe_act_and_mul", "observed_cu129_sm90_packed_bf16_silu"),
        ("moe_sum", "observed_cu129_sm90_unmasked_bf16_sum"),
        ("rmsnorm", "observed_sm90_vllm_bf16_vec8_rmsnorm"),
        ("add_rmsnorm", "observed_sm90_vllm_bf16_vec8_add_rmsnorm"),
    )
    native_argmax = (kind is KernelType.VECTOR and launch.execution_variant == "reduce"
                     and attributes is not None and "operation" in attributes and attributes["operation"] == "argmax")
    if launch.algorithm == "cann_argmax_v2_fp32_int32_key3" and not native_argmax:
        raise ValueError("the 910B ArgMaxV2 launch requires a typed native argmax reduction")
    if kind is KernelType.VECTOR and (native_argmax
            or launch.algorithm in ("aclnn_moe_transpose", CANN_ROTARY_MUL_ALGORITHM,
                "vllm_ascend_split_qkv_rmsnorm_rope")
            or CANN_ROTARY_MUL_HEAD_ATTRIBUTE in attributes):
        normalize = source_launch_function(hardware_id, "normalize_cann_vector_launch")
        physical = attributes["model_input_shape"] if graph_padding else shape
        bound = normalize(launch, physical, attributes)
        if bound is not None:
            return bound
    parameters = dict(launch.parameters)
    pytorch_moe_sum_program = (kind is KernelType.VECTOR and launch.execution_variant == "moe_reduce"
        and launch.algorithm in ("pytorch_2_8_sum_out", "observed_moe_aux:moe_reduce")
        and launch.source_program is not None)
    if (_is_kda_chunk_source(kind, launch.execution_variant, attributes)
            or kind is KernelType.VECTOR and launch.execution_variant == "kimi_k3_kda_decode" and "spec_depth" in attributes):
        # Exact replay already checked all parameters, grid/block and options.
        return launch
    if kind is KernelType.FUSED_MOE and launch.source_program is not None:
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_marlin import MarlinExpertMatrixLaunches
        if (launch.algorithm != "vllm_marlin_moe_mxfp4_aggregate" or attributes is None
                or "marlin_matrix_reference" not in attributes
                or not isinstance(launch.source_program, MarlinExpertMatrixLaunches)):
            raise ValueError("FusedMoE source_program requires compiled MXFP4 expert matrices")
    elif (launch.source_program is not None
            and kind not in (KernelType.GEMM, KernelType.FLASH_ATTN, KernelType.VECTOR)):
        raise ValueError("unsupported launch source_program for this kernel kind")
    if kind is KernelType.VECTOR and launch.source_program is not None:
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import BlockStageProgram, StripedCopyProgram, IndexedRowsProgram, VectorCoreStageProgram
        program = launch.source_program
        if isinstance(program, StripedCopyProgram):
            if launch.execution_variant == "elementwise" and attributes["operation"] == "copy":
                valid = (program.read_bytes == program.read_stride == program.write_bytes == shape["dtype_bytes"]
                    and not program.integer_conversion)
            elif (launch.execution_variant == "elementwise" and attributes["operation"] == "cast_int32_int64"
                    or launch.execution_variant == "vllm_embedding_id_widen"):
                valid = (program.read_bytes, program.read_stride, program.write_bytes, program.integer_conversion) == (4, 4, 8, True)
            elif (launch.execution_variant == "vllm_logits_fp32_cast"
                    or launch.execution_variant == "elementwise" and attributes["operation"] == "cast_bf16_float32"):
                valid = (program.read_bytes, program.read_stride, program.write_bytes, program.integer_conversion) == (2, 2, 4, True)
            elif launch.execution_variant == "vllm_plain_greedy_sample" and attributes["stage"] == "output_int32":
                valid = (program.read_bytes, program.read_stride, program.write_bytes, program.integer_conversion) == (4, 8, 4, False)
            else:
                valid = False
            if not valid:
                raise ValueError("striped copy source program differs from semantic operand widths or operation")
        elif isinstance(program, VectorCoreStageProgram):
            validate = source_launch_function(hardware_id, "validate_vector_core_program")
            physical = attributes["model_input_shape"] if graph_padding else shape
            validate(launch, physical, shape, attributes)
        elif isinstance(program, BlockStageProgram):
            if sum(count for count, _ in program.classes) != launch.grid_size:
                raise ValueError("worker classes must match the complete launch grid")
            physical = attributes["model_input_shape"] if graph_padding else shape
            width = shape["dtype_bytes"]
            variant = launch.execution_variant
            if variant == "elementwise":
                expected = physical["element_count"] * width * (attributes["reads"] + attributes["writes"])
            elif variant == "gather":
                indices = attributes["index_count"]
                if graph_padding and indices:
                    if "rows" not in shape or indices != shape["rows"]:
                        raise ValueError("padded block gather needs one declared index per logical row")
                    indices = physical["rows"]
                expected = 2 * width * physical["element_count"] + indices * attributes["index_bytes"]
            elif variant == "vllm_logits_row_select":
                expected = 2 * width * physical["element_count"] + 8 * physical["rows"]
            elif variant == "rotary" and launch.algorithm == MACA_INDUCTOR_LLAMA_ROTARY:
                expected = 4 * physical["element_count"] + physical["seq_len"] * (8 + 2 * physical["head_dim"])
            elif variant == "silu":
                expected = 3 * width * physical["tok"] * physical["intermediate"]
            elif variant == "rmsnorm":
                expected = width * (2 * physical["rows"] + 1) * physical["hidden"]
            elif variant == "add_rmsnorm":
                expected = width * (4 * physical["rows"] + 1) * physical["hidden"]
            elif variant in ("moe_silu", "moe_mul", "moe_act_and_mul", "moe_sum", "moe_reduce"):
                if variant in ("moe_sum", "moe_reduce"):
                    operands = 1 + physical["topk"]
                    outputs = physical["tokens"] * physical["hidden"]
                else:
                    operands = 2 if variant == "moe_silu" else 3
                    outputs = physical["tokens"] * physical["topk"] * physical["intermediate"]
                if variant != "moe_act_and_mul":
                    fraction = attributes["work_fraction"]
                    slice_outputs = round(outputs * fraction)
                    if slice_outputs / outputs != fraction:
                        raise ValueError("the vector work fraction must identify an integral output slice")
                    outputs = slice_outputs
                expected = operands * width * outputs
            elif variant in ("moe_routing_weight_norm", "moe_routing_weight_scale"):
                weights = physical["tokens"] * physical["topk"]
                expected = 4 * (physical["tokens"] + weights * (2 if variant == "moe_routing_weight_scale" else 1))
            elif variant == "moe_router_logit_cast":
                expected = 6 * physical["tokens"] * physical["experts"]
            elif variant == "moe_routed_id_widen":
                expected = 12 * physical["tokens"] * physical["topk"]
            elif variant == "moe_topk":
                logits_bytes = 2 if launch.algorithm == "vllm_0_30_sm90_source_moe_topk" else 4
                expected = physical["tokens"] * (logits_bytes * physical["experts"] + 12 * physical["topk"])
            elif variant == "moe_expert_map_lookup":
                block_m = 16 if physical["tokens"] <= physical["experts"] else 64
                padded = physical["tokens"] * physical["topk"] + physical["experts"] * (block_m - 1)
                expected = 12 * (-(-padded // block_m))
            else:
                raise ValueError("block stages require supported vector semantics")
            if expected != program.logical_bytes:
                raise ValueError("block stages do not conserve the semantic vector operand extents")
        elif isinstance(program, IndexedRowsProgram):
            if launch.execution_variant not in ("gather", "vllm_logits_row_select") or shape["dtype_bytes"] != 2:
                raise ValueError("row gather source program requires typed row selection")
        else:
            raise TypeError("VECTOR launches carry no source program of this type")
    if kind is KernelType.GEMM and launch.algorithm in ("unindp_bank_commands", "timeloop_matrix_jobs"):
        if (launch.execution_variant != "gemm" or launch.grid != (1, 1, 1) or launch.block != (1, 1, 1)
                or launch.tiling is not None or launch.cluster is not None or launch.source_program is not None or parameters):
            raise ValueError("primitive matrix job requires one submission and its logical operands")
        return launch
    if kind is KernelType.GEMM and launch.algorithm == UNIDENTIFIED_GEMM_OBSERVATION:
        if launch.tiling is not None or launch.cluster is not None or launch.source_program is not None or parameters:
            raise ValueError("grid-only GEMM observations cannot claim a tile, source program or parameters")
        return launch
    if kind is KernelType.GEMM:
        if (launch.source_program is not None
                and not isinstance(
                    launch.source_program,
                    (CannGemmLaunchProgram, CannGemmTilePipelineProgram,
                     GpuCtaRasterProgram))):
            raise TypeError(
                "GEMM source_program must be a typed CANN tile program or "
                "GPU CTA raster program")
        required = {
            "compulsory_traffic", "weight_tile_rows", "mte2_tile_bytes",
            "aiv_mixed", "n_major_traffic",
            "split_k_partial_bytes_per_element",
            "split_k_partial_dram_bytes_per_element",
        }
        if "operand_transport_tma" in parameters:
            if parameters["operand_transport_tma"] != 1.0:
                raise ValueError("operand_transport_tma must declare a TMA source")
            required.add("operand_transport_tma")
        if "mcblas_live_output_ctas" in parameters:
            live_tiles = ((shape["b"] * shape["m"] + 31) // 32) * ((shape["n"] + 63) // 64)
            tiling = launch.tiling
            if (launch.algorithm not in ("metax_mcblas_gemm", "observed_mcblas_gemm:gemm")
                    or launch.execution_variant != "gemm"
                    or launch.block != (256, 1, 1) or launch.grid[2] != 1
                    or tiling is None or tiling.split_k != 1 or shape["k"] % 256
                    or dict(tiling.tile_shape) != {"m": 32, "n": 64, "k": 256}
                    or parameters["mcblas_live_output_ctas"] != live_tiles
                    or launch.grid_size <= live_tiles):
                raise ValueError("mcBLAS guarded output tiles disagree with launch geometry")
            required.add("mcblas_live_output_ctas")
        if "bf16_cooperative_tma_output" in parameters:
            tiling = launch.tiling
            if (parameters["bf16_cooperative_tma_output"] != 1.0
                    or launch.execution_variant != "gemm" or shape["b"] != 1
                    or launch.algorithm not in ("observed_gemm:gemm", "nvidia_cublaslt_gemm")
                    or "operand_transport_tma" not in parameters
                    or "cluster_output_m_tiles" not in parameters
                    or tiling is None or tiling.split_k != 1
                    or tiling.tile_shape["k"] != 64 or shape["k"] % 64
                    or (tiling.tile_shape["m"], tiling.tile_shape["n"], tiling.pipeline_depth,
                        parameters["cluster_output_m_tiles"]) not in (
                            (192, 192, 4, 1), (128, 320, 3, 2), (128, 256, 4, 2),
                            (192, 128, 5, 1), (128, 192, 5, 2))
                    or launch.cluster != (2, 1, 1) or launch.block != (384, 1, 1)
                    or launch.grid[0] != 2 or launch.grid[2] != 1):
                raise ValueError("BF16 cooperative TMA output requires its NVJet launch geometry")
            required.add("bf16_cooperative_tma_output")
        if "bf16_narrow_tma_output" in parameters:
            tiling = launch.tiling
            if (parameters["bf16_narrow_tma_output"] != 1.0
                    or launch.execution_variant != "gemm" or shape["b"] != 1
                    or launch.algorithm not in ("observed_gemm:gemm", "nvidia_cublaslt_gemm")
                    or not {"operand_transport_tma", "cluster_output_m_tiles", "cluster_output_n_tiles"}.issubset(parameters)
                    or (parameters["cluster_output_m_tiles"], parameters["cluster_output_n_tiles"]) != (1, 4)
                    or tiling is None or tiling.split_k != 1 or tiling.pipeline_depth != 16
                    or tiling.tile_shape["m"] not in (8, 16)
                    or (tiling.tile_shape["n"], tiling.tile_shape["k"]) != (64, 64)
                    or shape["n"] % 256 or shape["k"] % 64
                    or launch.cluster != (4, 1, 1) or launch.block != (384, 1, 1)
                    or launch.grid != (4, math.ceil(shape["m"] / tiling.tile_shape["m"]) * (shape["n"] // 256), 1)):
                raise ValueError("BF16 narrow TMA output requires its complete NVJet tile grid")
            required.add("bf16_narrow_tma_output")
        split_sources = BF16_NVJET_SMALL_M_SPLIT_K_SOURCES.intersection(parameters)
        if split_sources:
            if len(split_sources) != 1:
                raise ValueError("BF16 split-K launch must declare one compiled program")
            source, = split_sources
            tiling = launch.tiling
            if (parameters[source] != 1.0 or launch.execution_variant != "gemm"
                    or launch.algorithm not in ("observed_gemm:gemm", "nvidia_cublaslt_gemm")
                    or "operand_transport_tma" not in parameters
                    or tiling is None or tiling.split_k is None or tiling.split_k <= 1
                    or tiling.pipeline_depth != 16 or set(tiling.tile_shape) != {"m", "n", "k"}
                    or tiling.tile_shape["n"] != 64
                    or tiling.tile_shape["k"] != 64 or shape["k"] % 64
                    or launch.block != (384, 1, 1)):
                raise ValueError("BF16 split-K source requires its complete NVJet launch signature")
            if source == "cublaslt_bf16_64x8_split_k_source":
                # This original marker describes the four-CTA vertical program.
                cluster_m, cluster_n = 1, 4
                if tiling.tile_shape["m"] != 8:
                    raise ValueError("64x8 BF16 split-K source requires an eight-row tile")
            else:
                if not {"cluster_output_m_tiles", "cluster_output_n_tiles"}.issubset(parameters):
                    raise ValueError("BF16 split-K cluster source requires both output axes")
                cluster_m = parameters["cluster_output_m_tiles"]
                cluster_n = parameters["cluster_output_n_tiles"]
                if (tiling.tile_shape["m"], cluster_m, cluster_n) not in (
                        (8, 2, 4), (8, 4, 2), (16, 4, 2)):
                    raise ValueError("BF16 split-K cluster geometry disagrees with its compiled tile")
            clusters_per_split = (
                math.ceil(shape["b"] * shape["m"] / (tiling.tile_shape["m"] * cluster_m))
                * math.ceil(shape["n"] / (64 * cluster_n)))
            workers = int(cluster_m * cluster_n)
            if (launch.cluster != (workers, 1, 1)
                    or launch.grid != (workers, clusters_per_split * tiling.split_k, 1)):
                raise ValueError("BF16 split-K source requires its complete NVJet cluster grid")
            required.add(source)
        if "uniform_split_k_tiles" in parameters:
            if (parameters["uniform_split_k_tiles"] != 1.0
                    or "operand_transport_tma" not in parameters
                    or launch.tiling is None or launch.tiling.split_k is None
                    or launch.tiling.pipeline_depth is None
                    or launch.tiling.split_k <= 1
                    or launch.execution_variant not in ("gemm", "batched_gemm", "moe_router")
                    or shape["k"] % launch.tiling.tile_shape["k"]):
                raise ValueError("uniform split-K tiles require a split TMA K-tile loop")
            required.add("uniform_split_k_tiles")
        instruction_fields = {"tensor_instruction_m", "tensor_instruction_n", "tensor_instruction_k"}
        if instruction_fields & set(parameters):
            if not instruction_fields.issubset(parameters):
                raise ValueError("GEMM Tensor instruction geometry requires all three axes")
            if "operand_transport_tma" not in parameters or launch.tiling is None:
                raise ValueError("GEMM Tensor instruction geometry requires TMA tiling")
            instruction = tuple(parameters[f"tensor_instruction_{axis}"] for axis in ("m", "n", "k"))
            if any(value <= 0 or not value.is_integer() for value in instruction):
                raise ValueError("GEMM Tensor instruction axes must be positive integers")
            required |= instruction_fields
        cluster_fields = {"cluster_output_m_tiles", "cluster_output_n_tiles"}
        if cluster_fields & set(parameters):
            if not cluster_fields.issubset(parameters):
                raise ValueError("GEMM cluster output geometry requires both axes")
            if "operand_transport_tma" not in parameters or launch.cluster is None:
                raise ValueError("cluster operand reuse requires declared TMA transport and cluster")
            if launch.tiling is None:
                raise ValueError("cluster operand reuse requires output tiling")
            cluster_axes = tuple(parameters[name] for name in sorted(cluster_fields))
            if any(value <= 0 or not value.is_integer() for value in cluster_axes):
                raise ValueError("GEMM cluster output axes must be positive integers")
            if math.prod(cluster_axes) != math.prod(launch.cluster):
                raise ValueError("GEMM cluster output geometry does not conserve cluster CTAs")
            if any(grid % cluster for grid, cluster in zip(launch.grid, launch.cluster)):
                raise ValueError("GEMM physical grid must comprise complete clusters")
            required |= cluster_fields
        if isinstance(launch.source_program, GpuCtaRasterProgram) and launch.tiling is not None:
            raster = launch.source_program
            tile = launch.tiling.tile_shape
            rows = shape["m"] if launch.execution_variant == "batched_gemm" else shape["b"] * shape["m"]
            cm = cn = 1
            if raster.is_cluster_grouped and cluster_fields.issubset(parameters):
                cm, cn = map(int, cluster_axes)
            gemm_raster_shape(rows, shape["n"], shape["k"], tile["m"] * cm, tile["n"] * cn,
                              tile["k"], raster.k_slices)
        grouped_rows = (isinstance(launch.source_program, GpuCtaRasterProgram)
                        and launch.source_program.convention == "inductor_m_group")
        if (grouped_rows and launch.algorithm not in MACA_PARTITIONED_GEMM
                and launch.algorithm not in ("sm80_serial_split_k_reference", "sm80_parallel_split_k_reference")):
            raise ValueError("row bands require a mixed SM80 or partitioned MACA reference")
        if launch.algorithm == "sm80_balanced_reference" or launch.algorithm in MACA_PARTITIONED_GEMM:
            raster = launch.source_program
            if not isinstance(raster, GpuCtaRasterProgram) or launch.tiling is None:
                raise ValueError("balanced GEMM requires a direct grid and tiling")
            tile = launch.tiling.tile_shape
            mt = math.ceil(shape["b"] * shape["m"] / tile["m"])
            nt = math.ceil(shape["n"] / tile["n"])
            if (launch.execution_variant != "gemm" or launch.cluster is not None
                    or not (raster.is_direct_grid or raster.is_even_swizzle(mt, nt))
                    or launch.tiling.split_k != raster.k_slices
                    or raster.long_first_split_k_tiles != (raster.k_slices > 1)
                    or launch.grid != raster.grid(mt, nt)):
                raise ValueError("balanced GEMM requires the complete direct grid in its declared orientation")
        ordered_sm80 = launch.algorithm in SM80_ORDERED_GEMM
        parallel_sm80 = launch.algorithm in SM80_PARALLEL_GEMM
        direct_fp16 = launch.algorithm == "sm80_direct_store_reference"
        if (ordered_sm80 or parallel_sm80 or direct_fp16) and (
                launch.execution_variant != "gemm" or launch.cluster is not None
                or not isinstance(launch.source_program, GpuCtaRasterProgram)
                or (not grouped_rows and launch.source_program.convention != "none")
                or launch.tiling is None or launch.tiling.split_k != launch.source_program.k_slices
                or launch.source_program.long_first_split_k_tiles != (launch.tiling.split_k > 1)
                or launch.grid != launch.source_program.grid(
                    math.ceil(shape["b"] * shape["m"] / launch.tiling.tile_shape["m"]),
                    math.ceil(shape["n"] / launch.tiling.tile_shape["n"]))
                or (ordered_sm80 and parameters["split_k_partial_bytes_per_element"] != 0)
                or (parallel_sm80 and (launch.tiling.split_k < 2
                    or parameters["split_k_partial_bytes_per_element"] not in (2, 4)))):
            raise ValueError("SM80 requires balanced K slices with ordered FP16 or BF16 writes or independent planes")
        if (isinstance(launch.source_program, GpuCtaRasterProgram)
                and launch.source_program.long_first_split_k_tiles):
            if (launch.execution_variant != "gemm" or launch.tiling is None
                    or launch.tiling.split_k != launch.source_program.k_slices
                    or (launch.source_program.convention != "ogs_m_group"
                        and launch.grid[2] != launch.source_program.k_slices)
                    or launch.cluster is not None
                    or (not (ordered_sm80 or parallel_sm80) and parameters["split_k_partial_bytes_per_element"] != 4)
                    or shape["k"] % launch.tiling.tile_shape["k"]
                    or shape["k"] // launch.tiling.tile_shape["k"] < 2 * launch.tiling.split_k):
                raise ValueError("long-first split-K requires whole panels and a supported partial layout")
        if (isinstance(launch.source_program, GpuCtaRasterProgram)
                and launch.source_program.is_cluster_grouped):
            if (not cluster_fields.issubset(parameters)
                    or "operand_transport_tma" not in parameters
                    or launch.tiling is None
                    or launch.tiling.split_k != launch.source_program.k_slices):
                raise ValueError("cluster raster requires a TMA cluster launch with matching K slices")
            raster = launch.source_program
            if raster.cluster_x_axis is not None:
                cx, cy = raster.physical_xy(*cluster_axes)
                if launch.algorithm in SM90_LINEAR_CLUSTER_GEMM.values():
                    cx, cy = cx * cy, 1
                if launch.cluster != (cx, cy, 1):
                    raise ValueError("physical cluster disagrees with the declared output axes")
                if instruction_fields.issubset(parameters):
                    tile = launch.tiling.tile_shape
                    tx, ty = raster.physical_xy(tile["m"], tile["n"])
                    im, inn, ik = instruction
                    if tx % im or ty % inn or tile["k"] % ik:
                        raise ValueError("Tensor instruction geometry does not divide the physical GEMM tile")
            if launch.source_program.k_slices > 1 and (
                    launch.execution_variant != "gemm"
                    or not launch.source_program.uniform_split_k_tiles
                    or parameters["split_k_partial_bytes_per_element"] <= 0
                    or shape["k"] % launch.tiling.tile_shape["k"]
                    or launch.source_program.k_slices > shape["k"] // launch.tiling.tile_shape["k"]):
                raise ValueError(
                    "split cluster raster requires GEMM with uniform K tiles and external partials")
        if (launch.execution_variant == "moe_router"
                and "split_k_count_observed" in launch.parameters):
            # An observed-grid launch whose split count the record omits.
            required.add("split_k_count_observed")
        if launch.algorithm == "metax_mcblas_gemv":
            resource_fields = {"registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes"}
            if resource_fields.intersection(parameters):
                if (launch.execution_variant != "gemv" or not resource_fields.issubset(parameters)
                        or parameters["registers_per_thread"] <= 0
                        or any(not parameters[name].is_integer() for name in resource_fields)):
                    raise ValueError("mcBLAS GEMV requires integral compiler register and shared-memory resources")
                required |= resource_fields
        if launch.algorithm == "h200_vllm030_torch213_fp16_observed_gemm":
            required |= {"registers_per_thread", "dynamic_shared_bytes"}
        if launch.algorithm == "h200_vllm030_torch213_fp16_external_aggregate_gemm":
            required |= {"registers_per_thread", "dynamic_shared_bytes", "modeled_split_k",
                "modeled_partial_bytes_per_element", "split_k_count_observed"}
        if launch.algorithm == "h200_cublaslt129_bf16_external_aggregate_gemm":
            required |= {"modeled_split_k", "modeled_partial_bytes_per_element", "split_k_count_observed"}
    elif kind is KernelType.FLASH_ATTN:
        if (launch.source_program is not None
                and not isinstance(
                    launch.source_program, FiaCrossDomainLaunchProgram)):
            raise TypeError(
                "FLASH_ATTN source_program must be a typed FIA program")
        base_required = {
            "unpadded_flops", "mma_smem_bytes_per_flop",
            "split_scratch_dram_bytes_per_element",
            "page_table_bytes_per_kv_panel",
        }
        source_schedule_required = base_required | {
            "cann_source_m_base_size",
            "cann_source_s2_base_size",
            "cann_source_task_count",
            "cann_source_tensor_logical_operations",
            "cann_source_tensor_shape_efficiency",
            "cann_source_tensor_schedule_efficiency",
            "cann_source_vector_operations",
            "cann_source_vector_main_operations",
            "cann_source_vector_initialization_operations",
            "cann_source_vector_terminal_operations",
            "cann_source_vector_vec1_operations",
            "cann_source_vector_vec2_operations",
            "cann_source_vector_worker_count",
            "cann_source_vector_schedule_efficiency",
            "cann_source_vec1_read_bytes",
            "cann_source_mm2_score_read_bytes",
            "cann_source_vec2_mm2_read_bytes",
            "cann_source_vec2_state_read_bytes",
            "cann_source_flash_decode_terminal_read_bytes",
            "cann_source_vec1_write_bytes",
            "cann_source_nupdate_write_bytes",
            "cann_source_vec2_write_bytes",
            "cann_source_flash_decode_terminal_write_bytes",
            "cann_source_output_init_bytes",
            "cann_source_external_write_bytes",
            "cann_source_vec1_unique_write_bytes",
            "cann_source_vec2_unique_write_bytes",
            "cann_source_aiv_unique_write_bytes",
            "cann_source_mm1_unique_write_bytes",
            "cann_source_mm2_unique_write_bytes",
            "cann_source_aic_unique_write_bytes",
        }
        if set(parameters) == base_required:
            required = base_required
        elif "cann_source_vector_worker_count" in parameters:
            worker_count_value = parameters[
                "cann_source_vector_worker_count"]
            if (not worker_count_value.is_integer()
                    or worker_count_value <= 0):
                raise ValueError(
                    "FLASH_ATTN source Vector worker count must be a positive "
                    "integer")
            worker_count = int(worker_count_value)
            worker_fields = {
                "generic_operations", "exp_operations", "div_operations",
                "exp_invocations", "div_invocations",
            }
            worker_required = {
                f"cann_source_vector_worker_{worker}_{field}"
                for worker in range(worker_count)
                for field in worker_fields
            }
            required = source_schedule_required | worker_required
        else:
            required = source_schedule_required
        if set(parameters) != required:
            raise ValueError(
                "FLASH_ATTN launch parameter schema mismatch: "
                f"actual={sorted(parameters)}")
    elif kind is KernelType.FUSED_MOE:
        tiling = launch.tiling
        if tiling is None or not {"m", "n"}.issubset(tiling.tile_shape):
            raise ValueError("FUSED_MOE launch requires M and N tiles")
        required = {
            "group_size_m", "padded_rows", "mte2_tile_bytes",
            "weight_tile_rows", "operand_replay_a", "operand_replay_b",
        }
        cann_grouped_k_program = {
            "cann_depth_a1", "cann_depth_b1",
            "cann_step_ka", "cann_step_kb",
            "cann_step_m", "cann_step_n",
            "cann_db_l0a", "cann_db_l0b", "cann_db_l0c",
        }
        present_cann_program = set(parameters) & cann_grouped_k_program
        if present_cann_program:
            missing_cann_program = (
                cann_grouped_k_program - present_cann_program)
            if missing_cann_program:
                raise ValueError(
                    "FUSED_MOE CANN GroupedMatmul K program is incomplete: "
                    f"missing={sorted(missing_cann_program)}")
            required.update(cann_grouped_k_program)
        if "expert_parallel_size" in parameters:
            launch_ep = parameters["expert_parallel_size"]
            if (not launch_ep.is_integer() or launch_ep <= 1):
                raise ValueError(
                    "FUSED_MOE launch expert_parallel_size must be an "
                    "integer greater than one")
            required.add("expert_parallel_size")
        if "dynamic_shared_memory_bytes" in parameters:
            dynamic_shared_memory = parameters["dynamic_shared_memory_bytes"]
            if (not dynamic_shared_memory.is_integer()
                    or dynamic_shared_memory <= 0):
                raise ValueError(
                    "FUSED_MOE dynamic_shared_memory_bytes must be a "
                    "positive integer")
            required.add("dynamic_shared_memory_bytes")
        occupancy_parameters = {"registers_per_thread", "static_shared_bytes"}
        present_occupancy = set(parameters) & occupancy_parameters
        if present_occupancy:
            if (present_occupancy != occupancy_parameters
                    or "dynamic_shared_memory_bytes" not in parameters):
                raise ValueError("FUSED_MOE occupancy launch facts are incomplete")
            for name in occupancy_parameters:
                value = parameters[name]
                if (not value.is_integer() or value < 0
                        or (name == "registers_per_thread" and value == 0)):
                    raise ValueError(f"FUSED_MOE {name} must be a valid integer")
            required.update(occupancy_parameters)
        compiled_program_parameters = {"num_warps", "num_stages"}
        present_compiled_program = (
            set(parameters) & compiled_program_parameters)
        if present_compiled_program:
            # Two deployed configurations can share tile shape, block threads
            # and dynamic shared memory yet compile to different programs, so
            # these two source/compiler facts are recorded together or not at
            # all.
            if present_compiled_program != compiled_program_parameters:
                raise ValueError(
                    "FUSED_MOE compiled-program launch facts are incomplete: "
                    f"missing={sorted(compiled_program_parameters - present_compiled_program)}")
            for name in sorted(compiled_program_parameters):
                value = parameters[name]
                if not value.is_integer() or value <= 0:
                    raise ValueError(
                        f"FUSED_MOE {name} must be a positive integer")
            required.update(compiled_program_parameters)
        routed_weight_program_parameter = (
            SOURCE_FUSED_MOE_W2_ROUTED_WEIGHT_PROGRAM_PARAMETER)
        if MACA_BF16_W1_ROUTER_PROGRAM in parameters:
            if (parameters[MACA_BF16_W1_ROUTER_PROGRAM] != 1
                    or routed_weight_program_parameter in parameters
                    or attributes is None or attributes["expert_parallel_size"] != 1
                    or launch.execution_variant not in ("w1", "w2")
                    or launch.algorithm != f"triton_grouped_gemm:{launch.execution_variant}"):
                raise ValueError("C500 BF16 graph W1 router requires its matching grouped projection")
            required.add(MACA_BF16_W1_ROUTER_PROGRAM)
        if routed_weight_program_parameter in parameters:
            routed_weight_program = parameters[routed_weight_program_parameter]
            if (not routed_weight_program.is_integer()
                    or int(routed_weight_program) not in (0, 1)):
                raise ValueError(
                    "FUSED_MOE source W2 routed-weight program must be "
                    "zero or one")
            required.add(routed_weight_program_parameter)
    elif kind in (
            KernelType.EAGER_ATTN, KernelType.UNFUSED_MOE):
        required = set()
    elif kind in (
            KernelType.SPARSE_ATTN_INDEXER, KernelType.SPARSE_ATTN):
        required = set()
    elif kind is KernelType.KV_CACHE:
        if launch.execution_variant == "paged_kv_cache":
            allowed = {
                "kv_cache_slot_l1_bytes", "lowered_sfu_operations",
                SOURCE_VECTORIZED_KV_COPY_PARAMETER,
                SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER,
                SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER,
                "source_bound_resident_ctas_per_unit",
                SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER,
                SOURCE_SCALAR_KV_LOOP_PARAMETER,
                SOURCE_PYTORCH_CPP_EXTENSION_INDEPENDENT_CTA_MEMORY_TASK_PARAMETER,
                "cann_tiling_key",
            }
            if launch.algorithm == "vllm_0_11_sm90_source_kv_cache":
                allowed.update({"registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes"})
            unknown = set(parameters) - allowed
            if unknown:
                raise ValueError(
                    "KV_CACHE/paged_kv_cache launch parameter schema "
                    f"mismatch: unknown={sorted(unknown)}")
            required = set(parameters)
        elif launch.execution_variant in (
                "mla_kv_cache", "dsa_fp8_index_cache",
                "dsv4_compressed_state_cache",
                "dsv4_compressor_state_cache",
                "dsv4_qnorm_rope_kv_insert"):
            finish_launches = {
                "vllm_dsv4_c4_norm_rope_store_cutedsl": (4, 584, None, 1, 64),
                "vllm_dsv4_c4_indexer_norm_rope_store_triton": (4, 132, None, 1, 32),
                "vllm_dsv4_c128_compress_block8_cutedsl": (128, 584, "compress", 8, 256),
                "vllm_dsv4_c128_norm_rope_store_cutedsl": (128, 584, "store", 1, 256),
            }
            if launch.algorithm in finish_launches:
                ratio, record_bytes, stage, grid_multiplier, threads = finish_launches[launch.algorithm]
                if launch.execution_variant != "dsv4_compressed_state_cache":
                    raise ValueError("DSV4 finish launch requires the compressed-state variant")
                if (shape["compress_ratio"] != ratio or shape["state_bytes"] != record_bytes
                        or attributes["finish_stage"] != stage
                        or launch.block != (threads, 1, 1)
                        or (not graph_padding
                            and launch.grid != (shape["seq_len"] * grid_multiplier, 1, 1))):
                    raise ValueError("DSV4 finish launch disagrees with its source stage/storage")
            if launch.algorithm == "vllm_dsv4_c128_two_stage_aggregate_projection":
                required = {"dsv4_finish_store_grid", "dsv4_finish_store_block"}
                if launch.execution_variant != "dsv4_compressed_state_cache":
                    raise ValueError("DSV4 aggregate launch requires the compressed-state variant")
                if (attributes["finish_stage"] is not None
                        or shape["compress_ratio"] != 128
                        or shape["state_bytes"] != 584
                        or launch.grid != (shape["seq_len"] * 8, 1, 1)
                        or launch.block != (256, 1, 1)):
                    raise ValueError("DSV4 C128 aggregate launch must declare both source stages")
                if set(parameters) != required:
                    raise ValueError("DSV4 C128 aggregate store launch fields are incomplete")
                if (parameters["dsv4_finish_store_grid"] != shape["seq_len"]
                        or parameters["dsv4_finish_store_block"] != 256):
                    raise ValueError("DSV4 C128 aggregate store launch disagrees with source")
            else:
                required = set()
        else:
            raise AssertionError(
                "unhandled KV_CACHE launch variant: "
                f"{launch.execution_variant!r}")
    elif kind is KernelType.VECTOR:
        variant = launch.execution_variant
        if variant == "dsv41_save_compress_norm":
            tokens, batch, ratio = shape["rows"], shape["batch"], shape["compress_ratio"]
            programs = tokens if ratio == 1 else batch + (tokens + 1) // 2
            if (launch.algorithm != "vllm_0_30_sm90_v41_fused_save_compress_norm"
                    or launch.grid != (programs, 1, 1) or launch.block != (128, 1, 1) or parameters):
                raise ValueError("V4.1 fused save/compress/norm launch disagrees with its Triton source")
        if variant == "dsv4_short_context_topk":
            if (launch.algorithm != "vllm_dsv4_short_context_topk_triton"
                    or launch.grid != (shape["seq_len"], 1, 1)
                    or launch.block != (256, 1, 1) or parameters):
                raise ValueError("V4 short-context fill launch disagrees with source")
        vector_schema_cache_key = None
        if variant in ("rmsnorm", "add_rmsnorm"):
            vector_schema_cache_key = (
                variant,
                (shape["hidden"] == 128 or shape["hidden"] % 256 == 0)
                if variant == "rmsnorm" else None,
                frozenset(parameters),
                launch.algorithm,
            )
            if vector_schema_cache_key in _VECTOR_PARAMETER_SCHEMA_CACHE:
                allowed_schemas = _CachedVectorParameterSchemas(
                    _VECTOR_PARAMETER_SCHEMA_CACHE[
                        vector_schema_cache_key])
            else:
                allowed_schemas = _PrunedVectorParameterSchemas(parameters)
        else:
            allowed_schemas = [set()]
        if variant in ("dsv32_moe_route", "kimi_moe_route"):
            allowed_schemas = [{"dynamic_shared_bytes", "source_programmatic_stream_serialization"}]
        if variant == "fp8_group_quant":
            if launch.algorithm == "kimi_k31_fused_q_quant_weight_fold":
                allowed_schemas = [set()]
            elif launch.algorithm == "vllm_per_token_group_quant_8bit":
                allowed_schemas = [set(), {"source_bound_block_reduction"}]
            elif launch.algorithm in (VLLM027_EXPERT_QUANT, VLLM027_GROUP_CUDA, VLLM027_GROUP_TRITON):
                allowed_schemas = [{"input_row_stride"} if launch.algorithm == VLLM027_GROUP_TRITON
                                   else {"dynamic_shared_bytes"}]
            elif launch.algorithm == "vllm_0_30_sm90_deepgemm_group128_cuda_reference":
                select_deepgemm_input_quant_launch = source_launch_function(hardware_id, "select_deepgemm_input_quant_launch")
                if (not {"rows", "columns"}.issubset(shape) or shape["element_count"] != shape["rows"] * shape["columns"]
                        or launch != select_deepgemm_input_quant_launch(shape)):
                    raise ValueError("SM90 group quantizer launch must match actual rows, columns and template")
                allowed_schemas = [{"registers_per_thread", "dynamic_shared_bytes"}]
            elif launch.algorithm.startswith((
                    "vllm_0_30_sm90_group128_fp8_quant_",
                    "vllm_0_30_sm90_silu_mul_group128_fp8_quant_")):
                allowed_schemas = [{"dynamic_shared_bytes"}]
            else:
                allowed_schemas = []
        if (variant in K3_NOPE_KEY_VARIANTS and launch.algorithm == "vllm_0_30_sm90_k3_bf16_k_concat_cache_insert"
                or variant in K3_NOPE_QUERY_VARIANTS and launch.algorithm == "vllm_0_30_sm90_k3_bf16_q_concat_cache_insert"):
            allowed_schemas = [{"source_warps_per_row"}]
        if variant == "vllm_attention_state_merge" and launch.algorithm == "vllm_0_30_sm90_merge_attn_states_cuda_bf16_to_bf16":
            allowed_schemas = [{"dynamic_shared_bytes"}]
        if variant == "kimi_k3_moe_route" and launch.algorithm == "vllm_0_30_sm90_k3_sigmoid_bias_single_group_e896_k16_block":
            allowed_schemas = [{"dynamic_shared_bytes", "source_programmatic_stream_serialization"}]
        if variant in K3_NOPE_GATE_VARIANTS and launch.algorithm == "torch_2_13_sm90_inductor_static_k3_sigmoid_mul":
            allowed_schemas = [{"source_values_per_cta"}]
        if variant == "vllm_mtp_eager":
            schemas = {
                "pytorch_2_13_sm90_int64_to_int32": {"dynamic_shared_bytes", "source_values_per_thread"},
                "pytorch_2_13_sm90_argmax_float_long": {"dynamic_shared_bytes", "source_input_vector_size",
                    "source_global_partial_allocation_bytes", "source_global_semaphore_allocation_bytes"},
                "vllm_0_30_sm90_rejection_greedy_int32_bonus": {"source_max_spec_len", "source_synthetic_mode"},
                "vllm_0_30_sm90_mtp_prepare_next_token_padded": {"source_num_stages", "source_BLOCK_SIZE_TOKENS"},
                "vllm_0_30_sm90_mtp_prepare_inputs_padded": {"source_num_stages"},
                "vllm_0_30_sm90_mtp_step_slot_mapping_metadata": {
                    "source_num_stages", "source_block_size", "source_max_model_len", "source_blocks_per_request"},
            }
            if launch.algorithm == "pytorch_2_13_sm90_argmax_bfloat16_long":
                allowed_schemas = [schemas["pytorch_2_13_sm90_argmax_float_long"]]
            elif launch.algorithm in ("pytorch_2_13_sm90_row_index_singleton",
                    "pytorch_2_13_sm90_row_index_scalar", "pytorch_2_13_sm90_vectorized_row_index_vec16"):
                allowed_schemas = [set()]
            elif launch.algorithm in ("pytorch_2_13_sm90_int32_vector_index",
                    "pytorch_2_13_sm90_int64_vector_index", "pytorch_2_13_sm90_mtp_int32_index_put"):
                allowed_schemas = [{"dynamic_shared_bytes"}]
            elif launch.algorithm.startswith(("pytorch_2_13_sm90_int32_sub_one_vec",
                    "pytorch_2_13_sm90_int32_add_one_vec", "pytorch_2_13_sm90_int32_clamp_min_zero_vec",
                    "pytorch_2_13_sm90_int32_subtract_vec")):
                allowed_schemas = [{"dynamic_shared_bytes", "source_values_per_thread"}]
            elif launch.algorithm == "pytorch_2_13_sm90_stack_int64_cat_alignedK":
                allowed_schemas = [{"dynamic_shared_bytes", "source_input_begin",
                    "source_input_count", "source_output_columns"}]
            else:
                allowed_schemas = [schemas[launch.algorithm]]
        if variant == "kimi_k3_attn_res":
            allowed_schemas = [{"source_block_l", "source_block_d"}]
        if variant == "vllm_embedding_id_widen":
            allowed_schemas = ([{"dynamic_shared_bytes", "source_values_per_thread"}]
                if launch.algorithm == "pytorch_2_13_sm90_int32_to_int64" else [{"registers_per_thread", "values_per_thread"}])
        if variant == "vocab_parallel_embedding" and launch.algorithm in (
                "vllm_0_30_sm80_vocab_parallel_embedding_int32_vec16", "vllm_0_30_sm90_vocab_parallel_embedding_int32_vec16"):
            allowed_schemas = [{"dynamic_shared_bytes"}]
        if variant == "vllm_logits_gather_reorder" and launch.algorithm in (
                "pytorch_2_13_sm90_strided_copy_bf16", "pytorch_2_13_sm90_strided_copy_fp16"):
            allowed_schemas = [{"dynamic_shared_bytes"}]
        if variant == "vllm_logits_row_select":
            allowed_schemas = ([set()] if attributes is not None and ("torch213_index_aligned" in attributes
                    or "source_dummy_run" in attributes)
                else [{"registers_per_thread", "values_per_thread"}])
        if (variant == "vllm_logits_fp32_cast" or variant == "vllm_plain_greedy_sample"
                and attributes is not None and attributes["stage"] == "output_int32"):
            allowed_schemas = ([{"dynamic_shared_bytes", "source_values_per_thread"}]
                if launch.algorithm.startswith("pytorch_2_13_sm90_")
                else [{"registers_per_thread", "values_per_thread"}])
        if variant == "vllm_plain_greedy_sample" and attributes is not None and attributes["stage"] == "argmax":
            allowed_schemas = ([{"dynamic_shared_bytes", "source_input_vector_size",
                "source_global_partial_allocation_bytes", "source_global_semaphore_allocation_bytes"}]
                if launch.algorithm == "pytorch_2_13_sm90_argmax_float_long" else
                [{"registers_per_thread", "values_per_thread", "input_vector_size",
                  "dynamic_shared_bytes", "static_shared_bytes", "global_partial_bytes", "global_semaphore_bytes"}])
        if (variant == "elementwise" and attributes is not None
                and attributes["operation"] == "cast_int32_int64"):
            allowed_schemas = ([{"dynamic_shared_bytes", "source_values_per_thread"}]
                if launch.algorithm == "pytorch_2_13_sm90_int32_to_int64" else [{"registers_per_thread", "values_per_thread"}])
        if (variant == "gather" and attributes is not None and "engram_lookup_layout" in attributes
                and launch.algorithm == "vllm_0_30_engram_uva_lookup"):
            allowed_schemas = [set(), {"registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes"}]
        if variant == "gather" and attributes is not None and "index_select_source" in attributes:
            allowed_schemas = [{"registers_per_thread", "values_per_thread"}]
        if variant in ("rmsnorm", "add_rmsnorm"):
            allowed_schemas.extend((
                {"input_reread_count"},
                {"input_reread_count", "lowered_sfu_operations"},
            ))
            allowed_schemas.extend(
                schema | {
                    "norm_reduction_tree_flops",
                    "norm_epsilon_add_flops",
                }
                for schema in tuple(allowed_schemas)
            )
            allowed_schemas.extend(
                schema | {"rstd_output_bytes"}
                for schema in tuple(allowed_schemas)
            )
            allowed_schemas.extend(
                schema | {"cann_rmsnorm_rstd_transfer_bytes"}
                for schema in tuple(allowed_schemas)
                if variant == "rmsnorm"
            )
            allowed_schemas.extend(
                schema | {
                    "lowered_vector_input_operations",
                    "lowered_vector_output_operations",
                    "norm_weight_l2_copies",
                }
                for schema in tuple(allowed_schemas)
            )
            allowed_schemas.extend(
                schema | {"lowered_vector_reduce_operations"}
                for schema in tuple(allowed_schemas)
                if "lowered_vector_input_operations" in schema
            )
            allowed_schemas.extend(
                schema | {
                    "cann_tiling_key", "cann_tiling_payload_bytes",
                    "norm_block_factor",
                }
                for schema in tuple(allowed_schemas)
            )
            if variant in ("rmsnorm", "add_rmsnorm"):
                allowed_schemas.extend(
                    schema | {"source_bound_block_reduction"}
                    for schema in tuple(allowed_schemas)
                )
                allowed_schemas.extend(
                    schema | {SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER}
                    for schema in tuple(allowed_schemas)
                    if ("source_bound_block_reduction" in schema
                        or variant == "add_rmsnorm")
                )
            if variant == "add_rmsnorm":
                allowed_schemas.extend(
                    schema | {"source_bound_add_rmsnorm_single_n_dag"}
                    for schema in tuple(allowed_schemas)
                    if "cann_tiling_key" in schema
                )
                allowed_schemas.extend(
                    schema | {"source_bound_add_rmsnorm_row_group_dag"}
                    for schema in tuple(allowed_schemas)
                    if "cann_tiling_key" in schema
                )
                allowed_schemas.extend(
                    schema | {"source_bound_add_rmsnorm_split_d_dag"}
                    for schema in tuple(allowed_schemas)
                    if "cann_tiling_key" in schema
                )
            elif variant == "rmsnorm":
                allowed_schemas.extend(
                    schema | {"source_bound_rmsnorm_single_row_dag"}
                    for schema in tuple(allowed_schemas)
                    if "cann_tiling_key" in schema
                )
                allowed_schemas.extend(
                    schema | {"source_bound_rmsnorm_row_group_dag"}
                    for schema in tuple(allowed_schemas)
                    if "cann_tiling_key" in schema
                )
                allowed_schemas.extend(
                    schema | {"source_bound_rmsnorm_split_d_dag"}
                    for schema in tuple(allowed_schemas)
                    if "cann_tiling_key" in schema
                )
                # CANN 8.5.1 MERGE_N (key 2) publishes its row-group extent
                # and the host tiler's is_performance flag alongside the
                # source identity; both are discrete launch facts the key-2
                # worker program needs and no other key defines.
                allowed_schemas.extend(
                    schema | {
                        "source_bound_rmsnorm_merge_n_dag",
                        "norm_merge_n_row_factor",
                        "norm_merge_n_performance_flag",
                    }
                    for schema in tuple(allowed_schemas)
                    if "cann_tiling_key" in schema
                )
            else:
                raise AssertionError(
                    f"unexpected normalization variant: {variant!r}")
            # GPU launch packages publish the reduction-tree and epsilon
            # work together, while the fixed CANN sources expose only the
            # scalar epsilon add here (ReduceSum is retained as its own
            # dependency service).  Extend this optional source fact after
            # all NORM schema variants have been composed so it remains
            # compatible with rstd/lowered/tiling/DAG fields without
            # weakening the closed schema boundary.
            allowed_schemas.extend(
                schema | {"norm_epsilon_add_flops"}
                for schema in tuple(allowed_schemas)
                if "norm_epsilon_add_flops" not in schema
            )
            allowed_schemas.extend(
                schema | {SOURCE_BF16_CONVERSION_OPERATIONS_PARAMETER}
                for schema in tuple(allowed_schemas)
            )
            if variant in ("rmsnorm", "add_rmsnorm"):
                allowed_schemas.extend(
                    schema | {
                        SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER}
                    for schema in tuple(allowed_schemas)
                )
            allowed_schemas.extend(
                schema | {
                    SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER}
                for schema in tuple(allowed_schemas)
            )
        if variant in ("rotary", "rope"):
            if (variant, launch.algorithm) in (("rotary", "observed_sm90_vllm_qk_rotary:rotary"),
                                              ("rope", "vllm_0_30_sm90_source_rope")):
                compiled_rotary = {"warp_instructions_lower_bound", "rotary_integer_lane_operations"}
                allowed_schemas.append(compiled_rotary)
                rotary_dim = shape["head_dim"] if variant == "rotary" else shape["rotary_dim"]
                if rotary_dim % 64 == 0:
                    allowed_schemas.append(compiled_rotary | {"rotary_cache_path_bytes"})
            rotary_schemas = (
                {"rotary_cache_path_bytes"},
                {
                    "rotary_cache_path_bytes",
                    "rotary_position_path_bytes",
                },
                {"rotary_cache_path_bytes", "lowered_sfu_operations"},
            )
            rotary_schemas += tuple(
                schema | {"rotary_position_path_bytes"}
                for schema in rotary_schemas
                if "rotary_position_path_bytes" not in schema
            )
            rotary_schemas += tuple(
                schema | {
                    SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER}
                for schema in rotary_schemas
            )
            rotary_schemas += tuple(
                schema | {SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER}
                for schema in rotary_schemas
                if SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER
                in schema
            )
            allowed_schemas.extend(rotary_schemas)
            allowed_schemas.extend(
                schema | {SOURCE_QK_ROPE_LOOP_PARAMETER}
                for schema in tuple(allowed_schemas)
            )
            for program_parameter in (
                    SOURCE_METAX_ROPE_VLLM_0_8_5_ABI10_PROGRAM_PARAMETER,
                    SOURCE_METAX_ROPE_VLLM_0_9_1_ABI11_PROGRAM_PARAMETER,
                    SOURCE_METAX_ROPE_VLLM_0_24_0_ABI13_PROGRAM_PARAMETER):
                allowed_schemas.extend(
                    schema | {program_parameter}
                    for schema in tuple(allowed_schemas)
                    if SOURCE_QK_ROPE_LOOP_PARAMETER in schema
                )
            allowed_schemas.extend(
                schema | {SOURCE_BF16_CONVERSION_OPERATIONS_PARAMETER}
                for schema in tuple(allowed_schemas)
            )
            atb_rope_schema = {
                "cann_tiling_key",
                "lowered_vector_operations",
                "source_bound_atb_bf16_rope_dag",
                "atb_rope_slice_elements",
                "atb_rope_rotary_coefficient",
                "atb_rope_cos_format",
            }
            atb_rope_schema.add(
                SOURCE_CANN_ROPE_INDEX_SELECT_COUNT_PARAMETER)
            # The public torch_npu RoPE entry has two GatherV3 prefixes
            # before it dispatches the ATB body.  Keep their selected
            # versioned program and typed entry payload in the normalized
            # launch contract: Dataset and Serving must not infer either at
            # prediction time.
            atb_rope_schema.update({
                SOURCE_CANN_ROPE_GATHER_V3_PROGRAM_PARAMETER,
                "cann_rope_gather_v3_real_core_num",
                "cann_rope_gather_v3_selected_row_bytes",
                "cann_rope_gather_v3_tiling_payload_bytes",
            })
            allowed_schemas.append(atb_rope_schema)
            allowed_schemas.append({"cann_tiling_key"})
        if variant == "qkv_rmsnorm_rope":
            allowed_schemas = [{
                SOURCE_VLLM_ASCEND_SPLIT_QKV_RMSNORM_ROPE_PROGRAM_PARAMETER,
                "qk_batch_rows_per_tile",
                "v_batch_rows_per_tile",
                "source_ub_bytes",
            }]
        if variant in ("rotary", "rope"):
            allowed_schemas.append({"lowered_sfu_operations"})
        if variant == "moe_compute_expert_tokens":
            allowed_schemas = [{
                "cann_tiling_key",
                "cann_moe_compute_expert_tokens_mix_aiv_1_0",
            }]
        if variant == "moe_finalize_routing":
            allowed_schemas = [{"cann_tiling_key"}]
        if variant in (
                "moe_init_routing", "moe_init_routing_v2",
                "moe_init_routing_v3"):
            # The CANN 8.5.1 MoeInitRouting manifest declares a zero-AIC,
            # one-AIV MIX_AIV task.  This is a launch topology fact, not a
            # tunable predictor parameter, and it must not be admitted for
            # other vector variants.
            allowed_schemas = [{"cann_moe_init_routing_mix_aiv_1_0"}]
            if variant == "moe_init_routing" and "active_num" in attributes:
                allowed_schemas = [{"cann_moe_init_routing_mix_aiv_1_0", "cann_tiling_key"}]
            elif variant != "moe_init_routing" and "tokens_per_expert" in attributes:
                allowed_schemas.append({"cann_moe_init_routing_mix_aiv_1_0", "cann_tiling_key"})
        if variant in ("activation", "silu"):
            allowed_schemas.append({"warp_instructions_lower_bound"})
            allowed_schemas.append({"lowered_vector_operations"})
            allowed_schemas.append({
                "lowered_vector_operations",
                "vector_exp_serial_invocations",
                "vector_div_serial_invocations",
            })
            allowed_schemas.append({
                "lowered_vector_operations",
                "vector_exp_serial_invocations",
                "vector_div_serial_invocations",
                "swiglu_base_row_len",
                "swiglu_base_col_len",
                "swiglu_total_tiles",
                "swiglu_queue_depth",
            })
            allowed_schemas.extend(
                schema | {SOURCE_VECTOR_ELEMENTS_PER_THREAD_PARAMETER}
                for schema in tuple(allowed_schemas)
            )
            allowed_schemas.extend(
                schema | {SOURCE_BF16_CONVERSION_OPERATIONS_PARAMETER}
                for schema in tuple(allowed_schemas)
            )
            allowed_schemas.extend(
                schema | {SOURCE_BOUND_WARP_SLOT2_INSTRUCTIONS_PARAMETER}
                for schema in tuple(allowed_schemas)
                if "warp_instructions_lower_bound" in schema
            )
            allowed_schemas.extend(
                schema | {
                    SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER}
                for schema in tuple(allowed_schemas)
            )
            allowed_schemas.append({
                SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER,
                SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER,
                SOURCE_BOUND_SILU_NONRECURRENT_CTA_PIPELINE_PARAMETER,
            })
            allowed_schemas.append({
                SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER,
                SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER,
                SOURCE_BOUND_SILU_NONRECURRENT_CTA_PIPELINE_PARAMETER,
                "warp_instructions_lower_bound",
            })
        if (variant == "moe_swiglu"
                and launch.algorithm == "aclnn_moe_swiglu"):
            allowed_schemas.append({
                "lowered_vector_operations",
                "vector_exp_serial_invocations",
                "vector_div_serial_invocations",
                "swiglu_base_row_len",
                "swiglu_base_col_len",
                "swiglu_total_tiles",
                "swiglu_queue_depth",
            })
        if variant in ("elementwise", "elementwise_pytorch_vec4"):
            allowed_schemas.append({"lowered_vector_operations"})
            if variant == "elementwise_pytorch_vec4":
                allowed_schemas.append({"warp_instructions"})
            if variant == "elementwise":
                elementwise_tbe_tiling_schema = {
                    "cann_tiling_key",
                    "cann_tiling_payload_bytes",
                    "elementwise_block_factor",
                    "elementwise_ub_factor",
                    "elementwise_input_queue_depth",
                    "elementwise_input_ping_pong_slots",
                    "elementwise_output_queue_depth",
                    SOURCE_CANN_BF16_ELEMENTWISE_DAG_PARAMETER,
                }
                allowed_schemas.extend(
                    schema | elementwise_tbe_tiling_schema
                    for schema in tuple(allowed_schemas)
                )
                allowed_schemas.extend(
                    schema | {
                        SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER}
                    for schema in tuple(allowed_schemas)
                )
                allowed_schemas.extend(
                    schema | {SOURCE_BF16_CONVERSION_OPERATIONS_PARAMETER}
                    for schema in tuple(allowed_schemas)
                )
                allowed_schemas.extend(
                    schema | {SOURCE_VECTOR_ELEMENTS_PER_THREAD_PARAMETER}
                    for schema in tuple(allowed_schemas)
                )
                allowed_schemas.extend(
                    schema | {
                        SOURCE_PYTORCH_BF16_BINARY_TENSOR_ITERATOR_TASK_PARAMETER}
                    for schema in tuple(allowed_schemas)
                    if SOURCE_BF16_CONVERSION_OPERATIONS_PARAMETER in schema
                )
            allowed_schemas.extend(
                schema | {SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER}
                for schema in tuple(allowed_schemas)
                if SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER
                in schema
            )
        if (variant == "elementwise"
                and launch.algorithm in (
                    "observed_flash_attention_copy:elementwise",
                    "observed_norm_input_materialization_copy:elementwise")):
            allowed_schemas.append({
                SOURCE_BOUND_TENSOR_ITERATOR_COPY_TASK_PARAMETER})
        if (variant == "elementwise"
                and launch.algorithm == (
                    "pytorch_2_4_metax_3_7_2_bf16_grouped_strided_copy")):
            allowed_schemas.append({
                SOURCE_METAX_BF16_GROUPED_STRIDED_COPY_PARAMETER,
                SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER,
                SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER,
            })
        if variant == "gemm_reduce":
            if launch.algorithm == "h200_cublaslt129_bf16_external_aggregate_reduce":
                allowed_schemas.append({"split_k_partial_bytes_per_element", "split_k_partial_dram_bytes_per_element",
                    "modeled_split_k", "modeled_partial_bytes_per_element", "split_k_count_observed"})
            if launch.algorithm == "h200_vllm030_torch213_fp16_external_aggregate_reduce":
                allowed_schemas.append({"registers_per_thread", "modeled_split_k",
                    "modeled_partial_bytes_per_element", "split_k_count_observed"})
            reducer_schema = {
                "split_k_partial_bytes_per_element",
                "split_k_partial_dram_bytes_per_element",
            }
            allowed_schemas.append(reducer_schema)
            allowed_schemas.append(reducer_schema | {"split_k_count_observed"})
            source_reducer_schema = reducer_schema | {
                SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER,
                SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER,
                "warp_instructions_lower_bound",
            }
            allowed_schemas.append(source_reducer_schema)
            if launch.algorithm == "observed_gemm_aux:gemm_reduce":
                allowed_schemas.append(source_reducer_schema | {
                    "registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes"})
        if variant == "rmsnorm":
            allowed_schemas.extend(
                schema | {
                    SOURCE_RMSNORM_VLLM_0_8_5_MACA_3_7_2_PROGRAM_PARAMETER}
                for schema in tuple(allowed_schemas)
            )
        source_task_schemas = []
        for schema in tuple(allowed_schemas):
            eligible = (
                (variant == "rmsnorm"
                 and {
                     "input_reread_count",
                     "norm_reduction_tree_flops",
                     "norm_epsilon_add_flops",
                }.issubset(schema))
                or (variant == "add_rmsnorm"
                    and {
                        "input_reread_count",
                        "norm_reduction_tree_flops",
                        "norm_epsilon_add_flops",
                    }.issubset(schema))
                or (variant in ("rotary", "rope")
                    and ("rotary_position_path_bytes" in schema
                         or SOURCE_QK_ROPE_LOOP_PARAMETER in schema))
                or (variant in ("activation", "silu")
                    and (not schema
                         or SOURCE_VECTOR_ELEMENTS_PER_THREAD_PARAMETER
                         in schema))
                or (variant == "elementwise_pytorch_vec4" and not schema)
                or (variant == "elementwise"
                    and SOURCE_BF16_CONVERSION_OPERATIONS_PARAMETER in schema)
                or (variant == "add_rmsnorm"
                    and "warp_instructions_lower_bound" in schema)
                or (variant == "rope"
                    and {
                        "warp_instructions",
                        "rotary_position_path_bytes",
                    }.issubset(schema))
                or (variant == "silu"
                    and "warp_instructions_lower_bound" in schema)
                or (variant == "elementwise_pytorch_vec4"
                    and "warp_instructions" in schema)
                or (variant == "elementwise"
                    and launch.algorithm
                    == "observed_flash_attention_copy:elementwise"
                    and "warp_instructions" in schema)
            )
            if eligible:
                source_task_schemas.append(
                    schema | {SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER})
        read_source_required = (
            (variant == "rmsnorm"
             and (shape["hidden"] == 128
                  or shape["hidden"] % 256 == 0))
            or variant == "silu"
            or (variant == "elementwise_pytorch_vec4"
                and shape["element_count"] % 1024 == 0)
            or (variant == "elementwise"
                and launch.algorithm
                == "observed_flash_attention_copy:elementwise")
        )
        allowed_schemas.extend(source_task_schemas)
        if variant == "rope" and launch.algorithm in ("rope", "observed_vector:rope"):
            allowed_schemas.append({
                "rotary_cache_path_bytes", "rotary_position_path_bytes",
                SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER,
                SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER,
                "warp_instructions_lower_bound", "rotary_integer_lane_operations",
            })
        if read_source_required:
            read_source_schemas = tuple(
                schema | {
                    SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER}
                for schema in source_task_schemas
            )
            allowed_schemas.extend(read_source_schemas)
            if variant == "rmsnorm":
                allowed_schemas.extend(
                    schema | {"norm_weight_l2_copies"}
                    for schema in (
                        *source_task_schemas, *read_source_schemas)
                )
            allowed_schemas.extend(
                schema | {SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER}
                for schema in read_source_schemas
            )
        if observed_resource_bound:
            allowed_schemas.append({"source_bound_resident_ctas_per_unit"})
        if launch.algorithm == "observed_sm90_vllm_bf16_vec8_rmsnorm" and "registers_per_thread" in parameters:
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import source_norm_grid_block
            schema = {"source_bound_resident_ctas_per_unit", "registers_per_thread",
                      "static_shared_bytes", "dynamic_shared_bytes"}
            if (set(parameters) != schema or variant != "rmsnorm"
                    or (parameters["registers_per_thread"], parameters["static_shared_bytes"],
                        parameters["dynamic_shared_bytes"]) != (30, 168, 0)
                    or launch.block_size >= 1024 or launch.block_size % 32
                    or (launch.grid, launch.block) != source_norm_grid_block(shape, variant, "vllm_0_30_0")):
                raise ValueError("SM90 weighted rank-two RMSNorm disagrees with its compiled CUB entry")
            allowed_schemas.append(schema)
        if launch.algorithm == "observed_sm90_vllm_bf16_vec8_add_rmsnorm":
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.cuda_vector import fused_add_rms_issue_bound
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import source_norm_grid_block
            expected_geometry = source_norm_grid_block(shape, "add_rmsnorm", "vllm_0_30_0")
            required = {"source_bound_resident_ctas_per_unit", "source_bound_block_reduction", "warp_instructions_lower_bound"}
            if (variant != "add_rmsnorm" or (launch.grid, launch.block) != expected_geometry
                    or set(parameters) != required or parameters["source_bound_resident_ctas_per_unit"] != 2048 // launch.block_size
                    or parameters["warp_instructions_lower_bound"] != fused_add_rms_issue_bound(
                        shape["rows"], shape["hidden"], launch.block_size)):
                raise ValueError("SM90 weighted vec8 Add-RMS launch disagrees with the compiled program")
            allowed_schemas.append(required)
        if variant == "rmsnorm" and launch.algorithm == "vllm_0_30_sm90_source_rmsnorm":
            allowed_schemas.append({"source_weighted_norm_input_rank", "source_bound_resident_ctas_per_unit"})
        if pytorch_moe_sum_program:
            allowed_schemas = [{"registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes",
                                "source_bound_resident_ctas_per_unit"}]
        if variant == "moe_act_and_mul":
            # The gated-activation program reads two operands per element and
            # publishes their per-wavefront request depth; it carries no other
            # launch facts.
            allowed_schemas.append({
                SOURCE_VLLM_0_24_0_ACT_AND_MUL_PROGRAM_PARAMETER,
                SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER,
                SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER,
            })
            allowed_schemas.append({
                SOURCE_VLLM_0_24_0_ACT_AND_MUL_PROGRAM_PARAMETER})
        if variant in (
                "rotary", "rope", "activation", "silu"):
            allowed_schemas.extend(
                schema | {
                    SOURCE_PYTORCH_CPP_EXTENSION_INDEPENDENT_CTA_MEMORY_TASK_PARAMETER}
                for schema in tuple(allowed_schemas)
            )
        if (variant in ("rmsnorm", "add_rmsnorm", "silu", "rope", "moe_topk", "moe_align",
                        "moe_align_small_batch", "moe_count_and_sort", "moe_act_and_mul", "moe_sum")
                and launch.algorithm == f"vllm_0_11_sm90_source_{variant}"):
            allowed_schemas.append({"registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes"})
        if variant == "moe_topk" and launch.algorithm == "vllm_0_30_sm90_source_moe_topk":
            allowed_schemas.append({"registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes"})
        if variant == "moe_topk" and launch.algorithm in V3_GROUPED_TOPK_ALGORITHMS:
            allowed_schemas.append({"registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes",
                "source_programmatic_stream_serialization"})
        if (variant == "elementwise" and (launch.algorithm in ("vllm_0_30_engram_post_wkv", "vllm_0_30_engram_stateless_hash", "vllm_0_30_engram_gather_lookback")
                or launch.algorithm.startswith(("v41_candidate_", "pytorch_2_13_engram_mask_")))
                or variant == "silu" and launch.algorithm in ("vllm_0_30_sm90_silu_mul_clamp_vec1", "vllm_0_30_sm90_silu_mul_clamp_vec8")
                or variant == "elementwise" and launch.algorithm.startswith(
                    ("pytorch_2_13_sm90_bf16_add_", "pytorch_2_13_sm90_bf16_sub_", "pytorch_2_13_sm90_bf16_mul_"))):
            allowed_schemas.append({"dynamic_shared_bytes"})
        if variant == "gather" and launch.algorithm == "vllm_0_30_sm90_k3_mla_context_key_concat_bf16":
            allowed_schemas.append({"dynamic_shared_bytes", "source_programmatic_stream_serialization"})
        if variant == "gather" and (launch.algorithm in ("vllm_0_30_sm90_concat_mla_q_d512_r64",
                "vllm_0_30_sm90_mla_context_gather_bf16", "vllm_0_27_1_sm90_mla_token_gather_bf16",
                "pytorch_2_13_sm90_mla_cat_strided_bf16",
                "pytorch_2_13_sm90_cat_vec16_bf16", "pytorch_2_13_sm90_cat_strided_bf16",
                "pytorch_2_13_sm90_strided_copy_bf16", "pytorch_2_13_sm90_strided_copy_fp16",
                "pytorch_2_13_sm90_strided_copy_fp32",
                "deepgemm_sm90_transpose_single_fp32_scale", "pytorch_2_13_sm90_int32_vector_index")
                or launch.algorithm.startswith("pytorch_2_13_sm90_embedding_")):
            allowed_schemas.append({"dynamic_shared_bytes"})
        if variant == "elementwise" and launch.algorithm in (
                "pytorch_2_13_sm90_sigmoid_bf16_vec8", "pytorch_2_13_sm90_scalar_mul_bf16_vec8"):
            allowed_schemas.append({"registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes"})
        if variant in ("dsv32_eh_norm", "dsv32_embed_eh_norm") and (
                launch.algorithm == f"vllm_0_30_sm90_{variant}_triton_3_7_1"
                or attributes is not None and "source_eh_norm_program" in attributes):
            if (attributes is None or "source_eh_norm_program" not in attributes
                    or launch.algorithm != f"vllm_0_30_sm90_{variant}_triton_3_7_1"
                    or launch.grid != (shape["rows"], 1, 1) or launch.block != (128, 1, 1)
                    or dict(parameters) != {"dynamic_shared_bytes": 16.0}):
                raise ValueError("SM90 EH norm launch disagrees with its offline compiler geometry")
            allowed_schemas.append({"dynamic_shared_bytes"})
        if (variant == "elementwise" and launch.algorithm in (
                "pytorch_2_13_sm90_fill_bf16", "pytorch_2_13_sm90_fill_fp16",
                "pytorch_2_13_sm90_fill_fp32", "pytorch_2_13_sm90_fill_int32",
                "pytorch_2_13_sm90_fill_int64")):
            allowed_schemas.append({"dynamic_shared_bytes"})
        if (variant in ("mhc_prenorm", "mhc_prenorm_broadcast")
                and launch.algorithm == "vllm_0_30_sm90_deepgemm_tf32_hc_prenorm"):
            allowed_schemas.append({
                "dynamic_shared_bytes", "source_n_splits", "source_shape_n",
                "source_shape_k", "source_block_m", "source_block_n",
                "source_block_k", "source_num_stages", "source_swizzle_cd_bytes"})
        if variant == "moe_sum" and launch.algorithm in (
                "vllm_0_27_1_sm90_source_moe_sum", "vllm_0_30_sm90_source_moe_sum"):
            if "source_unmasked_expert_sum" in parameters and parameters["source_unmasked_expert_sum"] != 1.0:
                raise ValueError("source_unmasked_expert_sum must select the absent expert-map branch")
            allowed_schemas.append({"source_unmasked_expert_sum"})
        if (variant in ("mhc_prenorm", "mhc_prenorm_broadcast")
                and launch.algorithm.startswith("vllm_0_30_sm90_mhc_tilelang_prenorm_m")):
            allowed_schemas.append({
                "source_n_splits", "source_tile_n", "source_block_m"})
        if set(parameters) not in allowed_schemas:
            raise ValueError(
                f"VECTOR/{variant} launch parameter schema mismatch: "
                f"actual={sorted(parameters)}")
        if (vector_schema_cache_key is not None
                and vector_schema_cache_key
                not in _VECTOR_PARAMETER_SCHEMA_CACHE):
            _VECTOR_PARAMETER_SCHEMA_CACHE[vector_schema_cache_key] = (
                frozenset({frozenset(parameters)}))
        required = set(parameters)
    else:
        raise ValueError(
            f"unhandled {kind.value} launch parameter contract")
    if (kind is KernelType.KV_CACHE and launch.execution_variant == "paged_kv_cache"
            and launch.algorithm == "vllm_0_11_sm90_source_kv_cache"):
        required = {"registers_per_thread", "static_shared_bytes", "dynamic_shared_bytes"}
    missing = required - set(parameters)
    unknown = set(parameters) - required
    if missing or unknown:
        raise ValueError(
            f"{kind.value} launch parameter schema mismatch: "
            f"missing={sorted(missing)}, unknown={sorted(unknown)}")
    if any(value < 0 for value in parameters.values()):
        raise ValueError(
            f"{kind.value} launch parameters cannot be negative: "
            f"{parameters}")
    if kind is KernelType.GEMM:
        for name in (
                "compulsory_traffic", "aiv_mixed", "n_major_traffic"):
            if parameters[name] not in (0.0, 1.0):
                raise ValueError(
                    f"GEMM launch parameter {name} must be 0 or 1")
        partial_bytes = parameters["split_k_partial_bytes_per_element"]
        partial_dram_bytes = parameters[
            "split_k_partial_dram_bytes_per_element"]
        if not partial_bytes.is_integer():
            raise ValueError(
                "GEMM split_k_partial_bytes_per_element must be integral")
        if not partial_dram_bytes.is_integer():
            raise ValueError(
                "GEMM split_k_partial_dram_bytes_per_element must be "
                "integral")
        if partial_dram_bytes not in (0.0, partial_bytes):
            raise ValueError(
                "GEMM split-K partial DRAM width must be zero or equal to "
                "the materialized partial width")
        split_k = None if launch.tiling is None else launch.tiling.split_k
        if split_k is not None:
            if (split_k == 1
                    and (partial_bytes != 0 or partial_dram_bytes != 0)):
                raise ValueError(
                    "non-split GEMM cannot declare a partial element width")
    elif kind is KernelType.FLASH_ATTN:
        if parameters["unpadded_flops"] not in (0.0, 1.0):
            raise ValueError(
                "FLASH_ATTN launch parameter unpadded_flops must be 0 or 1")
        if parameters["mma_smem_bytes_per_flop"] < 0:
            raise ValueError(
                "FLASH_ATTN mma_smem_bytes_per_flop cannot be negative")
        scratch_dram_width = parameters[
            "split_scratch_dram_bytes_per_element"]
        if (not scratch_dram_width.is_integer()
                or scratch_dram_width not in (0.0, 4.0)):
            raise ValueError(
                "FLASH_ATTN split scratch DRAM width must be zero or the "
                "four-byte FP32 materialized width")
        splits = (
            None if launch.tiling is None
            else launch.tiling.num_kv_splits)
        triton_partial = launch.algorithm in ("vllm_triton_grouped_mla_decode", "triton_grouped_mla_stage2")
        if splits == 1 and scratch_dram_width != 0.0 and not triton_partial:
            raise ValueError(
                "non-split FLASH_ATTN cannot declare a scratch DRAM width")
        page_table_bytes = parameters["page_table_bytes_per_kv_panel"]
        if (not page_table_bytes.is_integer()
                or page_table_bytes not in (0.0, 4.0)):
            raise ValueError(
                "FLASH_ATTN page-table access must be zero or one int32 "
                "entry per KV panel")
        if splits == 1 and page_table_bytes != 0.0:
            raise ValueError(
                "non-split FLASH_ATTN cannot declare page-table panel work")
        if "cann_source_task_count" in parameters:
            if (launch.source_program is None
                    and parameters[
                        "cann_source_vector_terminal_operations"] != 0.0):
                raise ValueError(
                    "FLASH_ATTN FlashDecode terminal lifecycle requires a "
                    "typed FIA main program")
            for name in (
                    "cann_source_task_count",
                    "cann_source_tensor_logical_operations",
                    "cann_source_vector_operations",
                    "cann_source_vector_main_operations",
                    "cann_source_vector_initialization_operations",
                    "cann_source_vector_terminal_operations",
                    "cann_source_vector_vec1_operations",
                    "cann_source_vector_vec2_operations",
                    "cann_source_vector_worker_count",
                    "cann_source_vec1_read_bytes",
                    "cann_source_mm2_score_read_bytes",
                    "cann_source_vec2_mm2_read_bytes",
                    "cann_source_vec2_state_read_bytes",
                    "cann_source_flash_decode_terminal_read_bytes",
                    "cann_source_vec1_write_bytes",
                    "cann_source_nupdate_write_bytes",
                    "cann_source_vec2_write_bytes",
                    "cann_source_flash_decode_terminal_write_bytes",
                    "cann_source_output_init_bytes",
                    "cann_source_external_write_bytes",
                    "cann_source_vec1_unique_write_bytes",
                    "cann_source_vec2_unique_write_bytes",
                    "cann_source_aiv_unique_write_bytes",
                    "cann_source_mm1_unique_write_bytes",
                    "cann_source_mm2_unique_write_bytes",
                    "cann_source_aic_unique_write_bytes"):
                if not parameters[name].is_integer():
                    raise ValueError(
                        f"FLASH_ATTN source parameter {name} must be integral")
            for name in (
                    "cann_source_task_count",
                    "cann_source_tensor_logical_operations",
                    "cann_source_vector_operations",
                    "cann_source_vector_main_operations"):
                if parameters[name] <= 0:
                    raise ValueError(
                        f"FLASH_ATTN source parameter {name} must be positive")
            for name in (
                    "cann_source_tensor_shape_efficiency",
                    "cann_source_tensor_schedule_efficiency",
                    "cann_source_vector_schedule_efficiency"):
                if not 0 < parameters[name] <= 1:
                    raise ValueError(
                        f"FLASH_ATTN source parameter {name} must be in "
                        "(0, 1]")
            if not math.isclose(
                    parameters["cann_source_vector_operations"],
                    parameters["cann_source_vector_main_operations"]
                    + parameters[
                        "cann_source_vector_terminal_operations"],
                    rel_tol=0.0, abs_tol=0.0):
                raise ValueError(
                    "FLASH_ATTN source Vector phases do not conserve "
                    "operations")
            if not math.isclose(
                    parameters["cann_source_vector_main_operations"],
                    parameters[
                        "cann_source_vector_initialization_operations"]
                    + parameters["cann_source_vector_vec1_operations"]
                    + parameters["cann_source_vector_vec2_operations"],
                    rel_tol=0.0, abs_tol=0.0):
                raise ValueError(
                    "FLASH_ATTN source Vec1/Vec2 phases do not conserve main "
                    "Vector operations")
            worker_count = int(parameters[
                "cann_source_vector_worker_count"])
            worker_operations = []
            for worker in range(worker_count):
                for service in ("generic", "exp", "div"):
                    operation_name = (
                        f"cann_source_vector_worker_{worker}_{service}_operations")
                    operation_value = parameters[operation_name]
                    if not operation_value.is_integer():
                        raise ValueError(
                            f"FLASH_ATTN source parameter {operation_name} "
                            "must be integral")
                    worker_operations.append(operation_value)
                for service in ("exp", "div"):
                    operation_name = (
                        f"cann_source_vector_worker_{worker}_{service}_operations")
                    invocation_name = (
                        f"cann_source_vector_worker_{worker}_{service}_invocations")
                    invocation_value = parameters[invocation_name]
                    if not invocation_value.is_integer():
                        raise ValueError(
                            f"FLASH_ATTN source parameter {invocation_name} "
                            "must be integral")
                    if ((parameters[operation_name] > 0)
                            != (invocation_value > 0)):
                        raise ValueError(
                            "FLASH_ATTN source worker Exp/Div operations and "
                            "invocations must be positive together")
            if not math.isclose(
                    math.fsum(worker_operations),
                    parameters["cann_source_vector_operations"],
                    rel_tol=0.0, abs_tol=0.0):
                raise ValueError(
                    "FLASH_ATTN source Vector workers do not conserve "
                    "operations")
            if (parameters["cann_source_external_write_bytes"]
                    < parameters["cann_source_output_init_bytes"]):
                raise ValueError(
                    "FLASH_ATTN external writes cannot be smaller than "
                    "output initialization")
            # The distinct AIV-written extent cannot exceed the bytes MTE3
            # actually moves through the same path.
            if (parameters["cann_source_aiv_unique_write_bytes"]
                    > parameters["cann_source_vec1_write_bytes"]
                    + parameters["cann_source_nupdate_write_bytes"]
                    + parameters["cann_source_vec2_write_bytes"]
                    + parameters[
                        "cann_source_flash_decode_terminal_write_bytes"]
                    + parameters["cann_source_output_init_bytes"]):
                raise ValueError(
                    "FLASH_ATTN distinct AIV writes exceed the AIV write "
                    "stream")
            # Likewise for the Fixpipe ring against the bytes the AIC
            # actually stores, which the Vector side reads back in full.
            if (parameters["cann_source_mm1_unique_write_bytes"]
                    > parameters["cann_source_vec1_read_bytes"]
                    or parameters["cann_source_mm2_unique_write_bytes"]
                    > parameters["cann_source_vec2_mm2_read_bytes"]
                    or parameters["cann_source_aic_unique_write_bytes"]
                    != parameters["cann_source_mm1_unique_write_bytes"]
                    + parameters["cann_source_mm2_unique_write_bytes"]):
                raise ValueError(
                    "FLASH_ATTN distinct AIC writes exceed the Fixpipe write "
                    "stream")
    elif kind is KernelType.FUSED_MOE:
        for name in (
                "group_size_m", "padded_rows",
                "operand_replay_a", "operand_replay_b"):
            if not parameters[name].is_integer():
                raise ValueError(
                    f"FUSED_MOE launch parameter {name} must be integral")
        for name in ("operand_replay_a", "operand_replay_b"):
            if parameters[name] <= 0:
                raise ValueError(
                    f"FUSED_MOE launch parameter {name} must be positive")
    elif kind in (KernelType.VECTOR, KernelType.KV_CACHE):
        for name in (
                "input_reread_count", "lowered_sfu_operations",
                "lowered_vector_operations", "lowered_vector_input_operations",
                "lowered_vector_reduce_operations",
                "lowered_vector_output_operations", "norm_weight_l2_copies",
                "norm_epsilon_add_flops", "norm_reduction_tree_flops",
                "rotary_cache_path_bytes", "rotary_position_path_bytes", "rotary_integer_lane_operations",
                "atb_rope_slice_elements",
                "atb_rope_rotary_coefficient",
                "cann_rope_gather_v3_real_core_num",
                "cann_rope_gather_v3_selected_row_bytes",
                "cann_rope_gather_v3_tiling_payload_bytes",
                "kv_cache_slot_l1_bytes",
                "rstd_output_bytes", "cann_rmsnorm_rstd_transfer_bytes",
                "norm_merge_n_row_factor",
                "cann_tiling_payload_bytes", "warp_instructions",
                "warp_instructions_lower_bound", "norm_block_factor",
                "source_bound_block_reduction",
                SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER,
                SOURCE_BOUND_SILU_NONRECURRENT_CTA_PIPELINE_PARAMETER,
                SOURCE_BF16_CONVERSION_OPERATIONS_PARAMETER,
                SOURCE_CANN_ROPE_GATHER_V3_PROGRAM_PARAMETER,
                SOURCE_QK_ROPE_LOOP_PARAMETER,
                SOURCE_SCALAR_KV_LOOP_PARAMETER,
                SOURCE_VECTORIZED_KV_COPY_PARAMETER,
                SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER,
                SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER,
                "source_bound_resident_ctas_per_unit",
                SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER,
                SOURCE_BOUND_TENSOR_ITERATOR_COPY_TASK_PARAMETER,
                SOURCE_BOUND_WARP_SLOT2_INSTRUCTIONS_PARAMETER,
                SOURCE_RMSNORM_VLLM_0_8_5_MACA_3_7_2_PROGRAM_PARAMETER,
                SOURCE_METAX_ROPE_VLLM_0_8_5_ABI10_PROGRAM_PARAMETER,
                SOURCE_METAX_ROPE_VLLM_0_9_1_ABI11_PROGRAM_PARAMETER,
                SOURCE_METAX_ROPE_VLLM_0_24_0_ABI13_PROGRAM_PARAMETER,
                SOURCE_VLLM_0_24_0_ACT_AND_MUL_PROGRAM_PARAMETER,
                SOURCE_VECTOR_ELEMENTS_PER_THREAD_PARAMETER):
            if name in parameters:
                value = parameters[name]
                if not value.is_integer() or value <= 0:
                    raise ValueError(
                        f"VECTOR {name} must be a positive integer")
        if (not graph_padding
                and "norm_epsilon_add_flops" in parameters
                and parameters["norm_epsilon_add_flops"]
                != float(shape["rows"])):
            raise ValueError(
                "VECTOR norm_epsilon_add_flops must equal one scalar add "
                "per normalization row")
        if ("source_bound_block_reduction" in parameters
                and parameters["source_bound_block_reduction"] != 1.0):
            raise ValueError(
                "VECTOR source_bound_block_reduction must equal one")
        if (SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER in parameters
                and parameters[
                    SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER] != 1.0):
            raise ValueError(
                "VECTOR source_bound_gpu_norm_cta_pipeline must equal one")
        if (SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER in parameters
                and launch.execution_variant not in (
                    "rmsnorm", "add_rmsnorm")):
            raise ValueError(
                "VECTOR source_bound_gpu_norm_cta_pipeline requires a GPU "
                "normalization launch")
        if SOURCE_BOUND_SILU_NONRECURRENT_CTA_PIPELINE_PARAMETER in parameters:
            if parameters[
                    SOURCE_BOUND_SILU_NONRECURRENT_CTA_PIPELINE_PARAMETER
                    ] != 1.0:
                raise ValueError(
                    "VECTOR source_bound_silu_nonrecurrent_cta_pipeline "
                    "must equal one")
            if (not graph_padding
                    and (launch.execution_variant != "silu"
                    or launch.grid != (shape["tok"], 1, 1)
                    or launch.grid_size < 108
                    or launch.block != (1024, 1, 1))):
                raise ValueError(
                    "VECTOR source_bound_silu_nonrecurrent_cta_pipeline "
                    "requires its BF16 full-device block1024 source domain")
        for source_loop_parameter in (
                SOURCE_QK_ROPE_LOOP_PARAMETER,
                SOURCE_SCALAR_KV_LOOP_PARAMETER,
                SOURCE_VECTORIZED_KV_COPY_PARAMETER):
            if (source_loop_parameter in parameters
                    and parameters[source_loop_parameter] != 1.0):
                raise ValueError(
                    f"VECTOR {source_loop_parameter} must equal one")
        metax_rope_program_markers = tuple(
            parameter for parameter in (
                SOURCE_METAX_ROPE_VLLM_0_8_5_ABI10_PROGRAM_PARAMETER,
                SOURCE_METAX_ROPE_VLLM_0_9_1_ABI11_PROGRAM_PARAMETER,
                SOURCE_METAX_ROPE_VLLM_0_24_0_ABI13_PROGRAM_PARAMETER,
            )
            if parameter in parameters)
        if len(metax_rope_program_markers) > 1:
            raise ValueError(
                "MetaX RoPE versioned program identities are mutually "
                "exclusive")
        if (SOURCE_QK_ROPE_LOOP_PARAMETER in parameters
                and len(metax_rope_program_markers) != 1):
            raise ValueError(
                "MetaX source Q/K RoPE loop requires exactly one "
                "versioned program identity")
        if metax_rope_program_markers:
            if SOURCE_QK_ROPE_LOOP_PARAMETER not in parameters:
                raise ValueError(
                    "MetaX RoPE program identity requires the C500 "
                    "source Q/K loop")
            expected_variant = (
                "rope"
                if metax_rope_program_markers[0]
                == SOURCE_METAX_ROPE_VLLM_0_8_5_ABI10_PROGRAM_PARAMETER
                else "rotary")
            if launch.execution_variant != expected_variant:
                raise ValueError(
                    "MetaX RoPE program identity disagrees with the "
                    f"versioned execution variant: expected "
                    f"{expected_variant!r}")
        if (SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER in parameters
                and parameters[
                    SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER] != 1.0):
            raise ValueError(
                "VECTOR source_bound_memory_dependency_task must equal one")
        if SOURCE_BOUND_TENSOR_ITERATOR_COPY_TASK_PARAMETER in parameters:
            dimensions = parameters[
                SOURCE_BOUND_TENSOR_ITERATOR_COPY_TASK_PARAMETER]
            if dimensions not in (3.0, 4.0):
                raise ValueError(
                    "VECTOR source_bound_tensor_iterator_copy_task must "
                    "equal three or four")
            if (variant != "elementwise"
                    or launch.algorithm not in (
                        "observed_flash_attention_copy:elementwise",
                        "observed_norm_input_materialization_copy:"
                        "elementwise")):
                raise ValueError(
                    "VECTOR TensorIterator copy task requires an observed "
                    "FlashAttention or Norm input-materialization "
                    "elementwise copy")
        if (SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER in parameters
                and launch.execution_variant not in (
                    "rmsnorm", "add_rmsnorm", "rotary", "rope", "elementwise",
                    "elementwise_pytorch_vec4", "paged_kv_cache",
                    "moe_act_and_mul", "gemm_reduce")):
            raise ValueError(
                "VECTOR source-bound L2 read warps require a source-audited "
                "RMSNorm, Rotary, Elementwise, gated-activation or KV-cache "
                "launch")
        if pytorch_moe_sum_program:
            if (not parameters["registers_per_thread"].is_integer() or parameters["registers_per_thread"] <= 0
                    or parameters["static_shared_bytes"] != 16 or parameters["dynamic_shared_bytes"] != 0):
                raise ValueError("Torch sum requires compiled registers/static shared and zero dynamic shared memory")
        if ("source_bound_resident_ctas_per_unit" in parameters and not pytorch_moe_sum_program
                and not observed_resource_bound
                and launch.algorithm != "vllm_0_30_sm90_source_rmsnorm"
                and (launch.execution_variant != "paged_kv_cache"
                     or SOURCE_BOUND_L2_READ_WARPS_PER_CTA_PARAMETER
                     not in parameters
                     or SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER
                     not in parameters)):
            raise ValueError(
                "VECTOR source-bound resident CTAs require a resource-bound source launch")
        if (SOURCE_BOUND_L2_READ_TRANSACTIONS_PER_WARP_PARAMETER in parameters
                and SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER
                not in parameters
                and not any(marker in parameters for marker in (
                    SOURCE_BOUND_GPU_NORM_CTA_PIPELINE_PARAMETER,
                    SOURCE_BF16_CONVERSION_OPERATIONS_PARAMETER,
                    SOURCE_METAX_BF16_GROUPED_STRIDED_COPY_PARAMETER,
                    SOURCE_QK_ROPE_LOOP_PARAMETER,
                    SOURCE_SCALAR_KV_LOOP_PARAMETER,
                    SOURCE_VECTORIZED_KV_COPY_PARAMETER,
                    SOURCE_VLLM_0_24_0_ACT_AND_MUL_PROGRAM_PARAMETER,
                    "warp_instructions_lower_bound",
                ))):
            raise ValueError(
                "VECTOR launch parameter schema mismatch: source-bound L2 "
                "reads require a source identity")
        if "source_bound_add_rmsnorm_single_n_dag" in parameters:
            if parameters[
                    "source_bound_add_rmsnorm_single_n_dag"] != 1.0:
                raise ValueError(
                    "VECTOR source_bound_add_rmsnorm_single_n_dag must "
                    "equal one")
            if (launch.execution_variant != "add_rmsnorm"
                    or parameters["cann_tiling_key"] != 33.0):
                raise ValueError(
                    "VECTOR source_bound_add_rmsnorm_single_n_dag requires "
                    "AddRmsNorm CANN key 33")
        if "source_bound_add_rmsnorm_row_group_dag" in parameters:
            if parameters[
                    "source_bound_add_rmsnorm_row_group_dag"] != 1.0:
                raise ValueError(
                    "VECTOR source_bound_add_rmsnorm_row_group_dag must "
                    "equal one")
            if (launch.execution_variant != "add_rmsnorm"
                    or parameters["cann_tiling_key"] != 30.0):
                raise ValueError(
                    "VECTOR source_bound_add_rmsnorm_row_group_dag requires "
                    "AddRmsNorm CANN key 30")
        if "source_bound_add_rmsnorm_split_d_dag" in parameters:
            if parameters[
                    "source_bound_add_rmsnorm_split_d_dag"] != 1.0:
                raise ValueError(
                    "VECTOR source_bound_add_rmsnorm_split_d_dag must "
                    "equal one")
            if (launch.execution_variant != "add_rmsnorm"
                    or parameters["cann_tiling_key"] != 31.0):
                raise ValueError(
                    "VECTOR source_bound_add_rmsnorm_split_d_dag requires "
                    "AddRmsNorm CANN key 31")
        if sum(
                name in parameters
                for name in (
                    "source_bound_add_rmsnorm_single_n_dag",
                    "source_bound_add_rmsnorm_row_group_dag",
                    "source_bound_add_rmsnorm_split_d_dag",
                )) > 1:
            raise ValueError(
                "VECTOR AddRMSNorm source DAG identities are mutually "
                "exclusive")
        if "source_bound_rmsnorm_single_row_dag" in parameters:
            if parameters["source_bound_rmsnorm_single_row_dag"] != 1.0:
                raise ValueError(
                    "VECTOR source_bound_rmsnorm_single_row_dag must equal "
                    "one")
            if (launch.execution_variant != "rmsnorm"
                    or parameters["cann_tiling_key"] != 0.0):
                raise ValueError(
                    "VECTOR source_bound_rmsnorm_single_row_dag requires "
                    "RmsNorm CANN key 0")
        if "source_bound_rmsnorm_row_group_dag" in parameters:
            if parameters["source_bound_rmsnorm_row_group_dag"] != 1.0:
                raise ValueError(
                    "VECTOR source_bound_rmsnorm_row_group_dag must equal "
                    "one")
            if (launch.execution_variant != "rmsnorm"
                    or parameters["cann_tiling_key"] != 0.0):
                raise ValueError(
                    "VECTOR source_bound_rmsnorm_row_group_dag requires "
                    "RmsNorm CANN key 0")
        if "source_bound_rmsnorm_split_d_dag" in parameters:
            if parameters["source_bound_rmsnorm_split_d_dag"] != 1.0:
                raise ValueError(
                    "VECTOR source_bound_rmsnorm_split_d_dag must equal "
                    "one")
            if (launch.execution_variant != "rmsnorm"
                    or parameters["cann_tiling_key"] != 1.0):
                raise ValueError(
                    "VECTOR source_bound_rmsnorm_split_d_dag requires "
                    "RmsNorm CANN key 1")
        if "source_bound_rmsnorm_merge_n_dag" in parameters:
            if parameters["source_bound_rmsnorm_merge_n_dag"] != 1.0:
                raise ValueError(
                    "VECTOR source_bound_rmsnorm_merge_n_dag must equal one")
            if (launch.execution_variant != "rmsnorm"
                    or parameters["cann_tiling_key"] != 2.0):
                raise ValueError(
                    "VECTOR source_bound_rmsnorm_merge_n_dag requires "
                    "RmsNorm CANN key 2")
            if parameters["norm_merge_n_row_factor"] < 1.0:
                raise ValueError(
                    "VECTOR RMSNorm MERGE_N row factor must be positive")
            if parameters["norm_merge_n_performance_flag"] not in (0.0, 1.0):
                raise ValueError(
                    "VECTOR RMSNorm MERGE_N is_performance flag must be "
                    "zero or one")
        if sum(
                name in parameters
                for name in (
                    "source_bound_rmsnorm_single_row_dag",
                    "source_bound_rmsnorm_row_group_dag",
                    "source_bound_rmsnorm_split_d_dag",
                    "source_bound_rmsnorm_merge_n_dag",
                )) > 1:
            raise ValueError(
                "VECTOR RMSNorm source DAG identities are mutually "
                "exclusive")
        if (not graph_padding
                and "source_bound_atb_bf16_rope_dag" in parameters):
            if parameters["source_bound_atb_bf16_rope_dag"] != 1.0:
                raise ValueError(
                    "VECTOR source_bound_atb_bf16_rope_dag must equal one")
            if launch.execution_variant not in ("rotary", "rope"):
                raise ValueError(
                    "VECTOR ATB BF16 RoPE DAG requires a RoPE launch")
            if parameters["atb_rope_rotary_coefficient"] != 2.0:
                raise ValueError(
                    "VECTOR ATB BF16 RoPE rotary coefficient must equal two")
            if parameters["atb_rope_cos_format"] != 0.0:
                raise ValueError(
                    "VECTOR ATB BF16 RoPE cos format must equal zero")
            if shape["head_dim"] % 32:
                raise ValueError(
                    "VECTOR ATB BF16 RoPE DAG requires a 32-element aligned "
                    "head dimension")
            if launch.execution_variant == "rope":
                if shape["rotary_dim"] != shape["head_dim"]:
                    raise ValueError(
                        "VECTOR ATB BF16 RoPE DAG requires full-dimension "
                        "semantics")
            expected_key = 24 if shape["seq_len"] >= 64 else 22
            if parameters["cann_tiling_key"] != float(expected_key):
                raise ValueError(
                    "VECTOR ATB BF16 RoPE tiling key disagrees with the "
                    "source selector")
            nominal_slice = 2_048 if expected_key == 24 else 4_096
            expected_slice = (
                nominal_slice // shape["head_dim"] * shape["head_dim"])
            if (expected_slice <= 0
                    or parameters["atb_rope_slice_elements"]
                    != float(expected_slice)):
                raise ValueError(
                    "VECTOR ATB BF16 RoPE slice disagrees with the selected "
                    "source kernel")
            query_elements = shape["num_query_heads"] * shape["head_dim"]
            key_elements = shape["num_kv_heads"] * shape["head_dim"]
            if query_elements % 64 or key_elements % 64:
                raise ValueError(
                    "VECTOR ATB BF16 RoPE DAG requires complete 64-element "
                    "Vector repeats")
            expected_lowered = (
                5 * shape["element_count"]
                + 2 * shape["seq_len"] * min(query_elements, expected_slice))
            worker_count = launch.grid_size
            base_tokens_per_worker, worker_remainder = divmod(
                shape["seq_len"], worker_count)
            second_mask_workers = (
                worker_count
                if expected_key == 24 and base_tokens_per_worker > 1
                else (
                    worker_remainder
                    if expected_key == 24 and base_tokens_per_worker == 1
                    else 0))
            expected_lowered += shape["head_dim"] * (
                worker_count + second_mask_workers)
            query_heads_per_slice = min(
                query_elements, expected_slice) // shape["head_dim"]
            mask_copy_operations = (
                (worker_count + second_mask_workers)
                * (query_heads_per_slice - 1)
                * shape["head_dim"] * 4)
            cos_sin_copy_operations = (
                shape["seq_len"] * 2 * (query_heads_per_slice - 1)
                * shape["head_dim"] * 2)
            half_rotation_copy_operations = (
                2 * shape["seq_len"] * (query_elements + key_elements))
            expected_lowered += (
                mask_copy_operations
                + cos_sin_copy_operations
                + half_rotation_copy_operations)
            if parameters["lowered_vector_operations"] != float(
                    expected_lowered):
                raise ValueError(
                    "VECTOR ATB BF16 RoPE lowered work disagrees with the "
                    "source program")
            gather_fields = {
                SOURCE_CANN_ROPE_INDEX_SELECT_COUNT_PARAMETER,
                SOURCE_CANN_ROPE_GATHER_V3_PROGRAM_PARAMETER,
                "cann_rope_gather_v3_real_core_num",
                "cann_rope_gather_v3_selected_row_bytes",
                "cann_rope_gather_v3_tiling_payload_bytes",
            }
            missing_gather_fields = gather_fields - set(parameters)
            if missing_gather_fields:
                raise ValueError(
                    "VECTOR public ATB RoPE GatherV3 launch is incomplete: "
                    f"missing={sorted(missing_gather_fields)}")
            if parameters[SOURCE_CANN_ROPE_INDEX_SELECT_COUNT_PARAMETER] != 2.0:
                raise ValueError(
                    "VECTOR public ATB RoPE requires exactly two GatherV3 "
                    "prefixes")
            gather_program = parameters[
                SOURCE_CANN_ROPE_GATHER_V3_PROGRAM_PARAMETER]
            if (not gather_program.is_integer()
                    or int(gather_program) != 10_330):
                raise ValueError(
                    "VECTOR public ATB RoPE GatherV3 must select the CANN "
                    "8.5.1 direct-row key 10330")
            gather_workers = parameters["cann_rope_gather_v3_real_core_num"]
            if not gather_workers.is_integer() or gather_workers <= 0:
                raise ValueError(
                    "VECTOR public ATB RoPE GatherV3 realCoreNum must be a "
                    "positive integer")
            selected_row_bytes = parameters[
                "cann_rope_gather_v3_selected_row_bytes"]
            if (not selected_row_bytes.is_integer()
                    or selected_row_bytes != float(
                        shape["seq_len"] * shape["head_dim"] * 2)):
                raise ValueError(
                    "VECTOR public ATB RoPE GatherV3 selected-row bytes "
                    "disagree with its BF16 [T, D] output ABI")
            if parameters["cann_rope_gather_v3_tiling_payload_bytes"] != 192.0:
                raise ValueError(
                    "VECTOR public ATB RoPE GatherV3 requires its fixed "
                    "192-byte CANN entry payload")
        for name in (
                "vector_exp_serial_invocations",
                "vector_div_serial_invocations"):
            if name in parameters:
                value = parameters[name]
                if not value.is_integer() or value <= 0:
                    raise ValueError(
                        f"VECTOR {name} must be a positive integer")
        if "cann_tiling_key" in parameters:
            validate = source_launch_function(hardware_id, "validate_cann_vector_tiling")
            validate(launch, shape, graph_padding, attributes)
        if "split_k_partial_bytes_per_element" in parameters:
            partial_bytes = parameters[
                "split_k_partial_bytes_per_element"]
            if not partial_bytes.is_integer() or partial_bytes <= 0:
                raise ValueError(
                    "VECTOR split_k_partial_bytes_per_element must be a "
                    "positive integer")
            partial_dram_bytes = parameters[
                "split_k_partial_dram_bytes_per_element"]
            if not partial_dram_bytes.is_integer():
                raise ValueError(
                    "VECTOR split_k_partial_dram_bytes_per_element must be "
                    "integral")
            if partial_dram_bytes not in (0.0, partial_bytes):
                raise ValueError(
                    "VECTOR split-K partial DRAM width must be zero or equal "
                    "to the materialized partial width")
    elif kind in (
            KernelType.EAGER_ATTN, KernelType.UNFUSED_MOE,
            KernelType.SPARSE_ATTN_INDEXER, KernelType.SPARSE_ATTN):
        pass
    else:
        raise ValueError(
            f"unhandled {kind.value} launch parameter validation")
    return launch


@dataclass(frozen=True)
class L2ExecutionContext:
    """Explicit cache history supplied by an execution owner.

    ``same_program_operand_replays`` counts immediately preceding launches
    that reuse this invocation's immutable operand allocations. Each result
    may use a distinct address. A predictor must conservatively account for
    result accesses in the operand's reuse interval before declaring it
    resident. Dataset capture and Serving lowering may supply different
    contexts while using the same launch program and predictor path.
    A cache flush discards prior-launch residency. Data brought into L2
    during this physical launch can still be reused until eviction.
    """

    same_program_operand_replays: int = 0
    cache_flushed_before_launch: bool = False

    def __post_init__(self) -> None:
        if type(self.cache_flushed_before_launch) is not bool:
            raise TypeError("cache_flushed_before_launch must be a boolean")
        value = self.same_program_operand_replays
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                "L2ExecutionContext same_program_operand_replays must be an "
                "integer")
        if self.cache_flushed_before_launch and value:
            raise ValueError("a flushed launch cannot retain operand replays")
        if value < 0:
            raise ValueError(
                "L2ExecutionContext same_program_operand_replays must be "
                "nonnegative")


def _matches_vector_launch(spec, expected):
    # Older serialized launches predate typed worker programs. A complete match
    # on the original physical contract can recover the selected program.
    if spec.launch == expected:
        return True
    if (spec.launch is not None and spec.launch.source_program is None
            and expected.source_program is not None
            and spec.launch == replace(expected, source_program=None)):
        object.__setattr__(spec, "launch", expected)
        return True
    return False


def _device_model(hardware_id):
    return hardware_id.rsplit("_", 1)[-1].upper()


def _sm90_source_device(hardware_id):
    """Name the target inside the supported set and list valid targets outside it."""
    if hardware_id in SM90_SOURCE_HARDWARE_IDS:
        return _device_model(hardware_id)
    return " or ".join(_device_model(device) for device in SM90_SOURCE_HARDWARE_IDS)


def _vector_source_launch(spec, variant, *, shape=None, attributes=None):
    """Use the same device dispatch as selection for self-contained Torch calls.

    At deserialization all physical inputs for these programs are on the
    call. No HWSpec, measurements, or a different device's defaults apply.
    """
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function

    select = source_launch_function(spec.hardware_id, "select_vector_launch")
    try:
        return select(spec.shape if shape is None else shape, spec.dtype, variant,
                      spec.attributes if attributes is None else attributes, None)
    except NotImplementedError as error:
        # A supplied physical call outside its selector domain is an
        # inconsistent specification. Do not turn it into an unbound call.
        if spec.launch is None:
            raise
        raise ValueError(
            f"{variant} requires its exact {_device_model(spec.hardware_id)} source launch. {error}"
        ) from error


@dataclass(frozen=True)
class KernelSpec:
    """A complete hardware modeling primitive consumed by predictors."""

    kind: KernelType
    hardware_id: str
    shape: Mapping[str, int] = field(default_factory=dict)
    dtype: Optional[str] = None
    variant: Optional[str] = None
    launch: Optional[LaunchConfig] = None
    transfer: Optional[PhysicalTransferConfig] = None
    attributes: Mapping[str, Any] = field(default_factory=dict)
    anonymous_l2_dirty_bytes: int = 0
    execution_support: str = "supported"
    unsupported_reason: Optional[str] = None
    l2_execution_context: L2ExecutionContext = field(
        default_factory=L2ExecutionContext)
    source_launches: Tuple[Tuple[str, LaunchConfig | PhysicalTransferConfig], ...] | None = None

    # Short graph in a paired device-Event capture with N and 2N identical
    # physical kernel nodes. Ordinary Serving graphs have no such pair.
    paired_graph_lower_nodes: Optional[int] = None

    @property
    def is_logical_constant_fill(self) -> bool:
        """An explicit source store with one destination and no input reads."""
        attrs = self.attributes
        if (self.kind is not KernelType.VECTOR or self.variant != "elementwise"
                or "source_component" not in attrs
                or (attrs["operation"], attrs["reads"], attrs["writes"]) != ("fill", 0, 1)):
            return False
        return (attrs["source_component"] == "contiguous_zero_fill"
                or attrs["source_component"] == "mla_empty_context_lse" and self.dtype == "fp32")

    @property
    def is_cann_norm_math(self) -> bool:
        """Public CANN row outputs, without native launch or tiling data."""
        return (self.kind is KernelType.VECTOR and self.variant in ("rmsnorm", "add_rmsnorm")
                and "source_storage_profile" in self.attributes
                and self.attributes["source_storage_profile"] == "vllm_ascend_cann")

    def _validate_specification_projection(self):
        """Keep explicitly projected source work disjoint from physical dispatch."""
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec

        if (self.attributes["source_projection_scope"] != "specification_roofline"
                or not (HWSpec.source_contract_supported("h200_partial_source_programs", self.hardware_id)
                        or HWSpec.source_contract_supported("aggregate_gpu_source_roofline", self.hardware_id))
                or self.launch is not None or self.source_launches is not None
                or self.execution_support != "unsupported" or "roofline_memory_scope" in self.attributes):
            raise ValueError(f"{self.variant} projection requires an unbound specification Roofline source")

    def has_ordinary_mhc_tilelang_launch(self, hardware) -> bool:
        """Check this physical launch against the active per-token TileLang provider."""
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function
        if (self.kind is not KernelType.VECTOR or self.hardware_id != hardware.hardware_id
                or not hardware.supports_source_contract("vllm_0_30_symbolic_mhc")):
            return False
        matches = source_launch_function(self.hardware_id, "has_ordinary_mhc_tilelang_launch")
        return matches(self, hardware)

    def has_legacy_init_worker_launch(self, hardware) -> bool:
        """Replay the physical selector for the legacy six-operand routing call."""
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import select_launch_config
        if (self.kind is not KernelType.VECTOR or self.variant != "moe_init_routing"
                or self.hardware_id != hardware.hardware_id or self.dtype != "bf16"
                or self.launch is None or self.launch.source_program is None
                or "active_num" not in self.attributes):
            return False
        expected = select_launch_config(self.hardware_id, self.kind, self.shape, self.dtype,
            self.variant, {**self.attributes, "launch_strategy": "heuristic"}, hardware)
        return self.launch == expected

    def validate_vllm030_vector_launch(self, hardware) -> None:
        """Recheck the physical grid, block and compiler parameters against current operands."""
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function
        if (self.kind is not KernelType.VECTOR or self.hardware_id != hardware.hardware_id
                or self.launch is None or self.execution_support != "supported"):
            raise ValueError("vLLM vector stage validation requires a bound launch and matching hardware")
        select = source_launch_function(self.hardware_id, "select_vllm030_vector_stage")
        if self.launch != select(self.shape, self.dtype, self.variant, self.attributes, hardware):
            raise ValueError(f"{self.variant} source geometry disagrees with its selected launch")

    def validate_k31_kda_launches(self, hardware) -> None:
        """Recheck the prepared packed segments, branch and ordered KDA stage launches."""
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function
        if (self.kind is not KernelType.VECTOR or self.hardware_id != hardware.hardware_id
                or "k31_kda_reference" not in self.attributes):
            raise ValueError("K3.1 KDA requires its prepared source stage contract")
        select = source_launch_function(self.hardware_id, "select_k31_prepared_kda_launches")
        if self.source_launches != select(self.shape, self.dtype, self.attributes, hardware):
            raise ValueError("K3.1 composite source stage geometry disagrees with its physical recipe")

    def validate_indexer_source_inputs(self, hardware) -> None:
        """Recheck caller-supplied chunk and launch geometry against its source."""
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import select_workload_source_launch_recipe
        binding = self.attributes["source_indexer_inputs"]
        expected = select_workload_source_launch_recipe(self.hardware_id, binding["shape"], "fp8",
            self.variant, binding["attributes"], hardware)
        roles = tuple(role for role, _ in expected)
        if len(roles) != len(set(roles)):
            expected = tuple((f"{index}_{role}", launch) for index, (role, launch) in enumerate(expected))
        if self.source_launches != expected:
            raise ValueError("indexer source geometry disagrees with its selected launches")

    def validate_dsa_indexer_launches(self, hardware) -> None:
        """Check prepared DSA launches against the source selector and row geometry."""
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import select_bounded_dsa_indexer_recipe
        if (self.kind is not KernelType.SPARSE_ATTN_INDEXER or self.variant not in
                ("dsa_indexer_prefill", "dsa_indexer_mixed", "dsa_indexer_decode")
                or self.hardware_id != hardware.hardware_id):
            raise ValueError("DSA indexer source launch validation requires its matching hardware and variant")
        expected = select_bounded_dsa_indexer_recipe(self.hardware_id, self.variant, self.shape,
                                                      self.attributes, hardware)
        if self.source_launches != expected:
            raise ValueError("DSA indexer disagrees with its selected source launch order or geometry")

    def validate_v41_indexer_launches(self, hardware) -> None:
        """Validate the full SM90 score or selection recipe with the live hardware."""
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function
        if (self.kind is not KernelType.SPARSE_ATTN_INDEXER or "v41_logits_width" not in self.attributes
                or self.hardware_id != hardware.hardware_id):
            raise ValueError("V4.1 launch validation requires the declared indexer stage and hardware")
        selector = {"score_inputs_and_logits": "select_v41_logits_recipe",
                    "row_topk": "select_v41_row_topk_recipe"}[self.attributes["v41_indexer_stage"]]
        expected = source_launch_function(self.hardware_id, selector)(self.shape, self.attributes, hardware)
        if self.source_launches != expected:
            raise ValueError("V4.1 indexer disagrees with its source launch geometry")

    def compiled_marlin_expert_matrices(self, hardware):
        """Validate the selected W13 and W2 against the explicit compiler contract."""
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function
        if (self.hardware_id != hardware.hardware_id or self.kind is not KernelType.FUSED_MOE
                or "marlin_matrix_reference" not in self.attributes):
            raise ValueError("compiled Marlin matrices require their source contract and matching hardware")
        selector = source_launch_function(self.hardware_id, "select_compiled_mxfp4_expert_matrices")
        expected = selector(self.shape, self.dtype, self.attributes, hardware)
        if self.variant == "routed_experts":
            program = self.launch.source_program
            if program is None:
                # Standalone aggregate specs predating the typed child launches
                # still specify the compiler reference and both physical operands.
                return expected
            actual = (program.w13, program.w2)
        else:
            stages = dict(self.source_launches)
            if "w13" not in stages or "weighted_w2" not in stages:
                raise ValueError("compiled K3 Marlin requires both W13 and weighted W2")
            actual = (stages["w13"], stages["weighted_w2"])
        if actual != expected:
            raise ValueError("Marlin W13/W2 disagree with the explicit SM90 compiler recipe")
        return actual

    def source_count_sort_grid(self):
        """Resolve the routed rows on the traversal axis of the selected CUDA ABI."""
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import moe_count_sort_grid
        if self.kind is not KernelType.VECTOR or self.variant != "moe_count_and_sort":
            raise ValueError("MoE count/sort geometry requires the routed sort stage")
        return moe_count_sort_grid(self.hardware_id, self.shape["tokens"] * self.shape["topk"])

    def validate_materialization_launch(self, hardware) -> None:
        """Validate source-selected gather geometry with its hardware input."""
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import select_launch_config
        if (self.kind is not KernelType.VECTOR or self.variant != "gather"
                or "materialization_source" not in self.attributes):
            raise ValueError("materialization validation requires a declared gather source")
        if not hardware.supports_source_contract("pytorch_2_4_maca_materialized_gather_launch"):
            raise ValueError("materialization source has no hardware launch binding")
        physical = self.attributes["model_input_shape"] if "model_input_shape" in self.attributes else self.shape
        policy = ("heuristic" if self.attributes["materialization_source"] == "pytorch_2_4_maca_index_select"
            else "observed")
        expected = select_launch_config(self.hardware_id, self.kind, physical, self.dtype, self.variant,
            {**self.attributes, "launch_strategy": policy}, hardware=hardware)
        if self.launch != expected and not (self.launch is not None and self.launch.source_program is None
                and self.launch == replace(expected, source_program=None)):
            raise ValueError("materialized gather requires its exact source-selected launch")

    def validate_legacy_bf16_external_launch(self, hardware) -> None:
        """Replay exact published CUDA12.9 geometry; modeled partitions stay explicit."""
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function
        main = "h200_cublaslt129_bf16_external_aggregate_gemm"
        reducer = "h200_cublaslt129_bf16_external_aggregate_reduce"
        if self.hardware_id not in CUBLASLT129_OBSERVED_HARDWARE:
            raise ValueError(f"no observed cuBLASLt 12.9 BF16 aggregate for {self.hardware_id}")
        if (self.dtype != "bf16" or self.launch is None
                or self.execution_support != "supported" or self.launch.tiling is not None
                or self.launch.source_program is not None or "source_gemm_runtime" in self.attributes
                or hardware is not None and hardware.hardware_id != self.hardware_id):
            raise ValueError("legacy BF16 aggregate requires its exact source/hardware/dtype contract")
        reduction = self.kind is KernelType.VECTOR and self.variant == "gemm_reduce"
        if reduction:
            if self.launch.algorithm != reducer or "source_gemm_shape" not in self.attributes:
                raise ValueError("legacy BF16 reducer requires its parent GEMM shape")
            parent = self.attributes["source_gemm_shape"]
        elif self.kind is KernelType.GEMM and self.variant == "gemm" and self.launch.algorithm == main:
            parent = self.shape
        else:
            raise ValueError("legacy BF16 aggregate stage disagrees with its algorithm")
        # This profile is the source-bound ordinary row-major A @ B.T
        # mathematical ABI; those fixed selector fields are not tile facts.
        selection = {"a_layout": "row_major", "b_layout": "row_major", "c_layout": "row_major",
            "trans_a": False, "trans_b": True, "has_bias": False, "epilogue": "none",
            **self.attributes, "launch_strategy": "observed"}
        select = source_launch_function(self.hardware_id, "select_legacy_bf16_external_aggregate_launch")
        expected = select(parent, self.dtype, "gemm",
            selection, hardware, reducer=reduction)
        if self.launch != expected or reduction and self.attributes["split_k"] != expected.parameters["modeled_split_k"]:
            raise ValueError("legacy BF16 aggregate geometry or explicit model assumption differs from its source row")

    def validate_observed_gemm_launch(self, hardware) -> None:
        """Replay an explicitly bound dense source against the supplied HWSpec."""
        if hardware.hardware_id != self.hardware_id:
            raise ValueError("observed GEMM validation requires matching hardware")
        self._validate_bound_fp16_gemm_launch(hardware)

    def _validate_bound_fp16_gemm_launch(self, hardware) -> None:
        """Exact source replay, including explicitly modeled external stages."""
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function
        single = "h200_vllm030_torch213_fp16_observed_gemm"
        main = "h200_vllm030_torch213_fp16_external_aggregate_gemm"
        reduce = "h200_vllm030_torch213_fp16_external_aggregate_reduce"
        if self.hardware_id not in TORCH213_FP16_OBSERVED_HARDWARE:
            raise ValueError(f"no observed Torch 2.13 FP16 GEMM launch for {self.hardware_id}")
        if (self.dtype != "fp16"
                or self.execution_support != "supported" or self.launch is None
                or "source_gemm_runtime" not in self.attributes
                or self.attributes["source_gemm_runtime"] != "vllm_0_30_torch_2_13_cu130_cublas13_1_1_fp16_unquantized"
                or self.launch.tiling is not None or self.launch.source_program is not None):
            raise ValueError("observed FP16 GEMM requires its exact H200 runtime/launch contract")
        attrs = {**self.attributes, "launch_strategy": "observed", "model_execution_version": "vllm_0_30_0"}
        if self.kind is KernelType.GEMM and self.variant == "gemm" and self.launch.algorithm in (single, main):
            name = ("select_real_fp16_single_gemm_launch" if self.launch.algorithm == single
                else "select_real_fp16_external_gemm_launch")
            expected = source_launch_function(self.hardware_id, name)(self.shape, self.dtype, self.variant, attrs, hardware)
        elif (self.kind is KernelType.VECTOR and self.variant == "gemm_reduce"
                and self.launch.algorithm == reduce and "source_gemm_shape" in self.attributes):
            select = source_launch_function(self.hardware_id, "select_real_fp16_external_gemm_launch")
            expected = select(self.attributes["source_gemm_shape"],
                self.dtype, "gemm", attrs, hardware, reducer=True)
            if self.attributes["split_k"] != expected.parameters["modeled_split_k"]:
                raise ValueError("aggregate reducer split count must match its explicit model assumption")
        else:
            raise ValueError("observed FP16 GEMM algorithm/kind disagrees with its source stage")
        if self.launch != expected:
            raise ValueError("observed FP16 GEMM launch disagrees with its actual source row")

    def validate_packed_sparse_launches(self, hardware):
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function
        if (self.hardware_id != hardware.hardware_id or self.kind is not KernelType.SPARSE_ATTN
                or "packed_sparse_program" not in self.attributes):
            raise ValueError("packed GLM sparse launches require their matching hardware and program")
        selector = source_launch_function(hardware.hardware_id, "select_packed_glm_sparse_recipe")
        if self.source_launches != selector(self.shape, self.dtype, self.variant, self.attributes, hardware):
            raise ValueError("packed GLM sparse launches disagree with their source geometry")

    def __post_init__(self) -> None:
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import (
            HWSpec,
            SCALE_UP_LINKS,
            configured_aggregate_design,
            configured_static_launch_hardware,
        )
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function
        validate_source_launches(self.source_launches)
        kind = KernelType.parse(self.kind)
        object.__setattr__(self, "kind", kind)
        from astermind.engine.compute.uni3sim.src.kernel.hardware_ids import canonical_hardware_id
        hardware_id = canonical_hardware_id(self.hardware_id)
        object.__setattr__(self, "hardware_id", hardware_id)
        modular_marlin = "modular_marlin_source" in self.attributes
        if modular_marlin and not (kind is KernelType.FUSED_MOE and self.variant == "kimi_k3_marlin_experts"):
            weight = self.attributes["routed_weight_dtype"]
            if (kind is not KernelType.FUSED_MOE or self.variant != "routed_experts" or hardware_id not in SM90_SOURCE_HARDWARE_IDS
                    or self.dtype != "bf16" or self.transfer is not None or self.source_launches is None
                    or "marlin_matrix_reference" in self.attributes or weight not in ("int4", "mxfp4")
                    or weight == "int4" and (self.launch is not None or self.execution_support != "unsupported"
                        or self.attributes["mathematical_program"] != "kimi_ep_marlin_swiglu_v1")
                    or weight == "mxfp4" and (self.launch is None
                        or self.launch.algorithm != "vllm_marlin_moe_mxfp4_aggregate")):
                raise ValueError(f"modular Marlin stages require the declared {_sm90_source_device(hardware_id)} W4A16 caller and compiler inputs")
        elif self.source_launches is not None:
            supported = ((kind is KernelType.VECTOR and self.variant in _KDA_CHUNK_VARIANTS
                    and "k31_kda_reference" in self.attributes)
                or (kind is KernelType.FUSED_MOE and self.variant == "kimi_k3_marlin_experts")
                or (kind is KernelType.SPARSE_ATTN and self.variant in ("dsa_sparse_prefill", "dsa_sparse_decode", "dsa_sparse_mixed"))
                or (kind is KernelType.SPARSE_ATTN_INDEXER and self.variant in ("dsa_indexer_prefill", "dsa_indexer_decode", "dsa_indexer_mixed"))
                or (kind is KernelType.SPARSE_ATTN_INDEXER and self.variant in ("dsv4_indexer_prefill", "dsv4_indexer_decode")
                    and ("v41_logits_width" in self.attributes or "source_indexer_inputs" in self.attributes)))
            if (not supported or hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.launch is not None
                    or self.transfer is not None or self.execution_support != "unsupported"):
                raise ValueError(f"selected source stages require an unbound {_sm90_source_device(hardware_id)} primitive with a stage predictor")
        if not isinstance(self.shape, Mapping):
            raise TypeError("KernelSpec.shape must be a mapping")
        if not isinstance(self.attributes, Mapping):
            raise TypeError("KernelSpec.attributes must be a mapping")
        if kind is KernelType.GEMM and "roofline_memory_scope" in self.attributes and self.launch is None:
            raise ValueError("explicit GEMM Roofline memory scope requires bound matrix operands")
        if (kind is KernelType.GEMM and "mathematical_program" in self.attributes
                and self.attributes["mathematical_program"] in UNQUANTIZED_16BIT_GEMM_DTYPES
                and (self.execution_support != "unsupported" or self.launch is not None)):
            raise ValueError("unquantized 16-bit mathematical GEMM requires an unbound matrix program")
        if ("mathematical_program" in self.attributes
                and self.attributes["mathematical_program"] in (
                    "dense_bf16_source_flops_bytes_v1", *BF16_EXPERT_MATH_CONTRACTS)):
            program = self.attributes["mathematical_program"]
            expert = kind is KernelType.FUSED_MOE
            if expert != (program in BF16_EXPERT_MATH_CONTRACTS):
                raise ValueError(f"BF16 source math {program} does not match {kind.value}")
            if expert and ("bf16_expert_model" in self.attributes or "graph_runtime_mode" in self.attributes
                    and program == "unquantized_bf16_grouped_swiglu_v1") and not HWSpec.source_contract_supported(
                    "vllm_unquantized_prepared_expert_source_recipe", hardware_id):
                raise ValueError(f"folded BF16 experts on {hardware_id} require the vLLM prepared expert source recipe")
            contract = BF16_EXPERT_MATH_CONTRACTS[program] if expert else "bf16_symbolic_vector_source_math"
            scope = "replicated_tokens_rank_local_experts" if expert else "specification_roofline"
            projected = "source_projection_scope" in self.attributes
            admitted = HWSpec.source_contract_supported(contract, hardware_id)
            if not admitted and kind is KernelType.VECTOR and self.variant == "elementwise" and self.attributes == {
                    "operation": "unary", "reads": 1, "writes": 1, "mathematical_program": "dense_bf16_source_flops_bytes_v1"}:
                contract = "bf16_scalar_multiply_math"
                admitted = HWSpec.source_contract_supported(contract, hardware_id)
            if (self.execution_support != "unsupported" or self.launch is not None
                    or projected and self.attributes["source_projection_scope"] != scope
                    or not projected and not admitted):
                raise ValueError(f"BF16 source math {program} for {kind.value}/{self.variant} on {hardware_id} "
                    f"requires no launch and either {contract} or source_projection_scope={scope!r}")
        if ("mathematical_program" in self.attributes
                and self.attributes["mathematical_program"] == "flashinfer_0_6_18_sm90_cutlass_block_fp8_ep"
                and (self.execution_support != "unsupported" or self.launch is not None
                     or not HWSpec.source_contract_supported("flashinfer_sm90_block_fp8_ep_math", hardware_id))):
            raise ValueError("FlashInfer block FP8 EP requires its unbound SM90 contract")
        if (isinstance(self.anonymous_l2_dirty_bytes, bool)
                or not isinstance(self.anonymous_l2_dirty_bytes, int)):
            raise TypeError(
                "KernelSpec anonymous_l2_dirty_bytes must be an integer")
        if self.anonymous_l2_dirty_bytes < 0:
            raise ValueError(
                "KernelSpec anonymous_l2_dirty_bytes must be nonnegative")
        if (self.paired_graph_lower_nodes is not None
                and (type(self.paired_graph_lower_nodes) is not int or self.paired_graph_lower_nodes <= 0)):
            raise ValueError("paired graph replay requires a positive integer lower node count")
        if not isinstance(self.l2_execution_context, L2ExecutionContext):
            raise TypeError(
                "KernelSpec l2_execution_context must be an "
                "L2ExecutionContext")
        if self.l2_execution_context.cache_flushed_before_launch and self.anonymous_l2_dirty_bytes:
            raise ValueError("a flushed launch cannot retain dirty L2 bytes")
        invalid_shape_keys = [
            name for name in self.shape if not isinstance(name, str) or not name
        ]
        if invalid_shape_keys:
            raise TypeError(
                f"shape keys must be non-empty strings: {invalid_shape_keys}")
        invalid_shape_types = {
            name: value for name, value in self.shape.items()
            if isinstance(value, bool) or not isinstance(value, int)
        }
        if invalid_shape_types:
            raise TypeError(
                f"shape dimensions must be integers: {invalid_shape_types}")
        normalized_shape = dict(self.shape)
        if any(v < 0 for v in normalized_shape.values()):
            raise ValueError(f"shape dimensions cannot be negative: {normalized_shape}")
        object.__setattr__(self, "shape", _immutable_mapping(normalized_shape))
        object.__setattr__(self, "attributes", _immutable_mapping(self.attributes))
        if "marlin_matrix_reference" in self.attributes and (kind is not KernelType.FUSED_MOE
                or self.variant not in ("routed_experts", "kimi_k3_marlin_experts")
                or self.attributes["marlin_matrix_reference"] != "vllm030_nvcc121_sm90_mxfp4"
                or hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.attributes["expert_parallel_size"] != 1
                or (self.variant == "routed_experts" and (self.launch is None
                    or self.launch.algorithm != "vllm_marlin_moe_mxfp4_aggregate"))
                or (self.variant == "kimi_k3_marlin_experts" and self.source_launches is None)):
            raise ValueError(f"compiled MXFP4 expert projection requires its explicit {_sm90_source_device(hardware_id)} EP-off Marlin path")
        if "k31_kda_reference" in self.attributes:
            if (kind is not KernelType.VECTOR or self.variant not in _KDA_CHUNK_VARIANTS
                    or self.attributes["k31_kda_reference"] != "triton371_sm90_static_first_torch213"
                    or self.attributes["stage"] not in ("chunk", "final_state_scatter") or self.source_launches is None
                    or "source_component" in self.attributes):
                raise ValueError("K3.1 static composite KDA requires its prepared source submissions")
        if (_is_kda_chunk_source(kind, self.variant, self.attributes)
                and (hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.dtype != "bf16"
                    or self.execution_support != "unsupported"
                    or self.unsupported_reason != "typed_service_unavailable" or self.launch is None)):
            raise ValueError("KDA chunk child requires its exact partial H200 BF16 or H20 BF16 source launch")
        if self.execution_support not in ("supported", "unsupported"):
            raise ValueError(
                "KernelSpec.execution_support must be supported or unsupported")
        if self.execution_support == "supported":
            if self.unsupported_reason is not None:
                raise ValueError(
                    "supported KernelSpec cannot declare unsupported_reason")
        elif self.execution_support == "unsupported":
            if self.unsupported_reason not in ("launch_selector_unavailable", "typed_service_unavailable"):
                raise ValueError(
                    "unsupported KernelSpec requires unsupported_reason="
                    "'launch_selector_unavailable' or 'typed_service_unavailable'")
            bound_k3_partial_launch = (
                kind is KernelType.VECTOR and self.hardware_id in SM90_SOURCE_HARDWARE_IDS
                and self.launch is not None and ((self.variant, self.launch.algorithm) in (
                    ("kimi_k3_kda_decode", "vllm_0_30_sm90_kda_packed_decode"),
                    ("kimi_k3_kda_decode", "vllm_0_30_sm90_kda_gated_rmsnorm"),
                    ("kimi_k3_kda_decode", "vllm_0_30_sm90_kda_causal_conv1d_update"),
                    ("kimi_k3_situ", "vllm_0_30_sm90_kimi_k3_situ_scalar"))
                    or (self.variant in ("kimi_k3_kda_prefill", "kimi_k3_kda_mixed", "kimi_k3_kda_context_prefill")
                        and self.launch.algorithm in ("vllm_0_30_sm90_kda_causal_conv1d_fwd",
                            "vllm_0_30_sm90_kda_gather_initial_states", "vllm_0_30_sm90_kda_gated_rmsnorm"))))
            legacy_router_div = (
                kind is KernelType.VECTOR and self.variant == "elementwise"
                and self.hardware_id in SM90_SOURCE_HARDWARE_IDS and self.launch is not None
                and self.launch.algorithm == "pytorch_2_8_sm90_moe_selected_weight_div"
                and "operation" in self.attributes and self.attributes["operation"] == "div")
            if self.unsupported_reason == "typed_service_unavailable":
                if _is_kda_chunk_source(kind, self.variant, self.attributes):
                    _validate_kda_chunk_source_launch(hardware_id, self.variant, self.shape, self.dtype,
                                                      self.attributes, self.launch)
                elif bound_k3_partial_launch:
                    select_vector_launch = source_launch_function(hardware_id, "select_vector_launch")
                    # These exact algorithms uniquely bind the source wrapper;
                    # state indices, bounds and activation parameters stay real
                    # caller facts. Source-component metadata is selection-only.
                    component = {
                        "kimi_k3_situ": "vllm_0_30_kimi_k3_ordinary_mlp",
                        "kimi_k3_kda_decode": "vllm_0_30_kimi_k3_triton_decode",
                        "kimi_k3_kda_prefill": "vllm_0_30_kimi_k3_triton_fresh_prefill",
                        "kimi_k3_kda_mixed": "vllm_0_30_kimi_k3_triton_mixed",
                        "kimi_k3_kda_context_prefill": "vllm_0_30_kimi_k3_triton_context_prefill",
                    }[self.variant]
                    source = {**self.attributes, "source_component": component}
                    expected = select_vector_launch(self.shape, self.dtype, self.variant, source, None)
                    if self.launch != expected:
                        raise ValueError(f"K3 partial source requires its exact {_device_model(hardware_id)} launch")
                elif legacy_router_div:
                    select_legacy_router_stage = source_launch_function(hardware_id, "select_legacy_router_stage")
                    source = {**self.attributes, "model_execution_version": "vllm_0_11_0",
                        "source_moe_router_stage": "normalize_div", "source_router_renormalize": True,
                        "source_input_layout": "contiguous_aligned_16"}
                    expected = select_legacy_router_stage(self.shape, self.dtype, self.variant, source, None)
                    if self.launch != expected:
                        raise ValueError(f"legacy router division requires its exact {_sm90_source_device(hardware_id)} broadcast launch")
                elif not (
                        kind is KernelType.VECTOR and self.variant == "vllm_plain_greedy_sample"
                        and self.hardware_id in SM90_SOURCE_HARDWARE_IDS and self.launch is not None
                        and "stage" in self.attributes and self.attributes["stage"] == "argmax"):
                    raise ValueError(f"typed-service refusal requires an exact bound {_sm90_source_device(hardware_id)} source launch")
        else:
            raise AssertionError(
                f"unhandled execution support: {self.execution_support!r}")

        if (kind is KernelType.VECTOR and self.variant == "elementwise"
                and "operation" in self.attributes and self.attributes["operation"] == "div"):
            if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.dtype != "fp32"
                    or self.execution_support != "unsupported"
                    or self.unsupported_reason != "typed_service_unavailable"
                    or self.launch is None
                    or self.launch.algorithm != "pytorch_2_8_sm90_moe_selected_weight_div"):
                raise ValueError(f"router division binds only its typed-service-unavailable {_sm90_source_device(hardware_id)} launch")

        compute_kinds = {
            KernelType.GEMM,
            KernelType.FLASH_ATTN,
            KernelType.EAGER_ATTN,
            KernelType.SPARSE_ATTN_INDEXER,
            KernelType.SPARSE_ATTN,
            KernelType.KV_CACHE,
            KernelType.FUSED_MOE,
            KernelType.UNFUSED_MOE,
            KernelType.VECTOR,
        }
        transfer_kinds = {
            KernelType.COMMUNICATION,
            KernelType.MEMCPY,
            KernelType.KV_OFFLOAD,
        }
        if kind in compute_kinds:
            if (self.launch is not None and self.launch.algorithm == "h200_cublaslt129_injected_gemm"
                    and hardware_id not in CUBLASLT129_OBSERVED_HARDWARE):
                raise ValueError(f"no observed cuBLASLt 12.9 GEMM launch for {hardware_id}")
            if ((self.launch is not None and self.launch.algorithm in (
                    "h200_cublaslt129_bf16_external_aggregate_gemm",
                    "h200_cublaslt129_bf16_external_aggregate_reduce"))
                    or kind is KernelType.VECTOR and self.variant == "gemm_reduce" and self.dtype == "bf16"
                    and (self.launch is None or self.launch.algorithm not in PACKED_SPLIT_K_REDUCERS)
                    and "source_gemm_shape" in self.attributes and "source_gemm_runtime" not in self.attributes):
                self.validate_legacy_bf16_external_launch(None)
            if ((kind is KernelType.GEMM or kind is KernelType.VECTOR and self.variant == "gemm_reduce")
                    and ("source_gemm_runtime" in self.attributes or self.launch is not None
                        and self.launch.algorithm in (
                            "h200_vllm030_torch213_fp16_observed_gemm",
                            "h200_vllm030_torch213_fp16_external_aggregate_gemm",
                            "h200_vllm030_torch213_fp16_external_aggregate_reduce"))):
                self._validate_bound_fp16_gemm_launch(None)
            if (kind is KernelType.VECTOR and self.variant in ("dsv32_fused_norm_rope", "dsv32_fused_q")
                    and "roofline_memory_scope" in self.attributes
                    and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.dtype != "bf16" or self.launch is None
                         or self.execution_support != "supported" or self.variant == "dsv32_fused_norm_rope"
                         and (self.attributes["mla_cache_dtype"] != "bf16"
                              or self.attributes["cache_slot_scope"] != "all_rows_valid_slots_projection"))):
                raise ValueError(f"V32 fusion Roofline scope requires a bound {_sm90_source_device(hardware_id)} BF16 source with active cache slots")
            if (kind is KernelType.VECTOR and self.variant == "dsv32_fused_norm_rope"
                    and self.attributes["cache_slot_scope"] == "no_metadata_no_cache_slots"
                    and (self.hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20")
                        or self.launch is not None or self.execution_support != "unsupported")):
                raise ValueError("V32 metadata=None fusion requires its unbound NVIDIA mathematical source")
            if (self.hardware_id in ("nvidia_rtx_pro_5500", "nvidia_rtx_pro_6000")
                    and (self.launch is not None or self.execution_support != "unsupported")):
                raise ValueError("RTX PRO parameter scenario requires unbound mathematical execution")
            if self.execution_support == "supported" and self.launch is None:
                raise ValueError(
                    f"supported {kind.value} requires a complete LaunchConfig")
            grid_only_observation = (
                self.launch is not None and self.launch.algorithm == UNIDENTIFIED_GEMM_OBSERVATION)
            if grid_only_observation and (kind is not KernelType.GEMM or hardware_id not in SM90_SOURCE_HARDWARE_IDS
                    or self.execution_support != "unsupported"
                    or self.unsupported_reason != "launch_selector_unavailable"):
                raise ValueError("grid-only GEMM observations require an unresolved execution contract on H200 or H20")
            if (self.execution_support == "unsupported" and self.launch is not None
                    and self.unsupported_reason != "typed_service_unavailable" and not grid_only_observation):
                raise ValueError(
                    f"unsupported {kind.value} cannot contain LaunchConfig")
            if self.transfer is not None:
                raise ValueError(f"{kind.value} cannot contain transfer configuration")
            if (self.dtype is None or not isinstance(self.dtype, str)
                    or not self.dtype.strip()):
                raise ValueError(f"{kind.value} requires dtype")
            if (self.variant is None or not isinstance(self.variant, str)
                    or not self.variant.strip()):
                raise ValueError(f"{kind.value} requires variant")
            normalized_variant = self.variant.strip().lower()
            v4_masked_hash = (kind is KernelType.FUSED_MOE and hardware_id in SM90_SOURCE_HARDWARE_IDS
                and self.dtype == "bf16" and self.attributes.get("routed_weight_dtype") == "mxfp4"
                and self.attributes.get("source_padding_routing") == "hash_topk_masked_ids_minus_one")
            prepared_alignment = (kind is KernelType.VECTOR and normalized_variant in ("moe_align", "moe_count_and_sort")
                                  and "source_moe_implementation" in self.attributes)
            if "source_valid_tokens" in self.attributes and not v4_masked_hash and not prepared_alignment and (
                    kind is not KernelType.FUSED_MOE or hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.dtype != "bf16"
                    or (normalized_variant == "routed_experts" and (
                        "mathematical_program" not in self.attributes
                        or self.attributes["mathematical_program"] != "unquantized_bf16_grouped_swiglu_v1"))
                    or (normalized_variant != "routed_experts" and (
                        normalized_variant not in ("w1", "w2") or self.launch is None
                        or self.launch.algorithm != f"vllm_0_30_sm90_unquantized_aligned_{normalized_variant}"))):
                raise ValueError(f"masked expert assignments require the vLLM 0.30 {_sm90_source_device(hardware_id)} BF16 EP2 source")
            if (kind is KernelType.VECTOR and normalized_variant in V4_VECTOR_ROOFLINE_LAUNCHES
                    and "roofline_memory_scope" in self.attributes and (hardware_id not in SM90_SOURCE_HARDWARE_IDS
                    or self.launch is None or self.launch.algorithm not in V4_VECTOR_ROOFLINE_LAUNCHES[normalized_variant])):
                raise ValueError("explicit V4 vector Roofline scope requires its bound SM90 source launch")
            if (normalized_variant == "projected_attention_path"
                    and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.execution_support != "unsupported"
                         or self.launch is not None or self.transfer is not None)):
                raise ValueError(f"projected Attention has only an unbound {_sm90_source_device(hardware_id)} source contract")
            fa3_metadata = (kind is KernelType.VECTOR and (normalized_variant == "fa3_prepare_varlen"
                or normalized_variant == "elementwise" and "mathematical_program" in self.attributes
                and self.attributes["mathematical_program"] == "vllm_0_30_fa3_aot_tail_clear"))
            if fa3_metadata and self.dtype != "int32":
                raise ValueError("FA3 prepare and metadata clear require INT32")
            if (kind is KernelType.KV_CACHE and normalized_variant == "dsv4_qnorm_rope_kv_insert"
                    and "mathematical_program" in self.attributes
                    and self.attributes["mathematical_program"] == "vllm_0_30_dspark_partial_context_insert_v1"
                    and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.execution_support != "unsupported"
                        or self.launch is not None)):
                raise ValueError(f"DSpark partial context insert requires its {_sm90_source_device(hardware_id)} unbound mathematical contract")
            if kind is KernelType.VECTOR and normalized_variant == "vllm_mtp_eager":
                version = self.attributes["model_execution_version"]
                expected_hardware = "nvidia_a800" if version == "vllm_0_11_0" else "nvidia_h200"
                if self.hardware_id != expected_hardware:
                    raise ValueError("Typed eager operations require their version-bound source hardware")
                if self.launch is None:
                    if self.execution_support != "unsupported":
                        raise ValueError("An unbound MTP operation requires explicit unsupported status")
                else:
                    if version != "vllm_0_30_0" or self.execution_support != "supported":
                        raise ValueError("Bound MTP controls require their pinned H200 source")
                    validate = source_launch_function(hardware_id, "validate_mtp_eager_launch")
                    validate(self.shape, self.dtype, self.attributes, self.launch)
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_mtp_position_mask"
                    and (self.hardware_id != ("nvidia_h200" if self.attributes["model_execution_version"] == "vllm_0_27_1" else "nvidia_a800") or self.execution_support != "unsupported"
                        or self.launch is not None)):
                raise ValueError("MTP position mask requires its version-bound unbound source contract")
            if (kind is KernelType.VECTOR and normalized_variant in ("moe_init_routing", "moe_abs", "moe_token_unpermute")
                    and "mathematical_program" in self.attributes
                    and (self.hardware_id != "ascend_910b" or self.dtype != "bf16"
                        or self.execution_support != "unsupported" or self.launch is not None)):
                raise ValueError("Ascend0.18 dispatch math requires BF16 and its unbound Ascend source")
            if (kind is KernelType.VECTOR and normalized_variant == "moe_topk"
                    and "source_program" in self.attributes
                    and self.attributes["source_program"] in ("vllm_0_11_bf16_sigmoid_bias_grouped_topk", "vllm_0_27_1_bf16_sigmoid_bias_grouped_topk")
                    and not HWSpec.source_contract_supported("vllm_0_27_1_symbolic_grouped_routing", self.hardware_id)):
                raise ValueError("DSV3 source grouped top-k requires its unbound mathematical contract")
            if (kind is KernelType.VECTOR and normalized_variant == "moe_topk" and "source_program" in self.attributes
                    and self.attributes["source_program"] == "vllm_0_27_1_fp32_sigmoid_bias_grouped_topk"
                    and (self.dtype != "fp32" or self.shape["tokens"] > 16
                        or not HWSpec.source_contract_supported("vllm_0_27_1_dsv3_router_float_out", hardware_id))):
                raise ValueError("V3 FP32 logits require a small Hopper gate batch")
            bound_v3_topk = (kind is KernelType.VECTOR and normalized_variant == "moe_topk"
                and self.launch is not None and self.launch.algorithm in V3_GROUPED_TOPK_ALGORITHMS)
            if bound_v3_topk:
                if (not HWSpec.source_contract_supported("vllm_0_27_1_fused_grouped_topk", hardware_id)
                        or self.execution_support != "supported" or "source_program" not in self.attributes
                        or self.attributes["source_program"] != f"vllm_0_27_1_{self.dtype}_sigmoid_bias_grouped_topk"
                        or "model_input_shape" in self.attributes
                        or self.launch != source_launch_function(hardware_id, "v3_grouped_topk_launch")(
                            self.shape, self.dtype, self.attributes)):
                    raise ValueError("V3 grouped top-k requires the exact unpadded H200 fused launch")
            bound_metax_topk = (kind is KernelType.VECTOR and normalized_variant == "moe_topk"
                and "source_program" in self.attributes
                and HWSpec.source_contract_supported("vllm_0_24_bf16_softmax_topk", self.hardware_id)
                and self.dtype == "bf16"
                and self.execution_support == "supported" and self.launch is not None
                and self.launch.algorithm == "vllm_0_24_metax_topk_gating_softmax"
                and self.attributes["source_program"] == "vllm_0_24_bf16_softmax_topk"
                and "mathematical_program" in self.attributes)
            if (kind is KernelType.VECTOR and normalized_variant == "moe_topk"
                    and "source_program" in self.attributes
                    and not bound_metax_topk and not bound_v3_topk
                    and ((self.hardware_id not in SM90_SOURCE_HARDWARE_IDS and (
                            "mathematical_program" not in self.attributes
                            or (self.hardware_id not in ("nvidia_a800", "metax_c500", "ascend_910b")
                                and not (configured_aggregate_design(hardware_id) == "gpu"
                                    and self.attributes["source_program"] in ("vllm_0_30_bf16_softmax_topk",
                                        "vllm_0_27_1_bf16_sigmoid_bias_grouped_topk")))))
                        or self.dtype != ("fp32" if self.attributes["source_program"] in ("vllm_0_11_fp32_sigmoid_bias_topk", "vllm_0_11_fp32_softmax_topk", "vllm_0_27_1_fp32_sigmoid_bias_grouped_topk", "sglang_0_5_19_fp32_sigmoid_bias_grouped_topk") else "bf16")
                        or self.execution_support != "unsupported" or self.launch is not None)):
                if self.attributes["source_program"] == "vllm_0_30_bf16_softmax_topk":
                    raise ValueError(f"source softmax top-k requires BF16 and an unbound mathematical program on {hardware_id}")
                raise ValueError("source top-k requires its declared logits dtype and an unbound source contract")
            if (kind is KernelType.VECTOR and normalized_variant == "moe_topk"
                    and "source_program" in self.attributes
                    and self.attributes["source_program"] == "vllm_0_18_bf16_softmax_topk"
                    and (not HWSpec.source_contract_supported("vllm_0_18_bf16_softmax_topk", self.hardware_id)
                        or "mathematical_program" not in self.attributes)):
                raise ValueError("0.18 softmax top-k requires its Ascend public mathematical source")
            if (kind is KernelType.VECTOR and normalized_variant == "moe_topk"
                    and "source_program" in self.attributes
                    and self.attributes["source_program"] == "vllm_0_24_bf16_softmax_topk"
                    and (not HWSpec.source_contract_supported("vllm_0_24_bf16_softmax_topk", self.hardware_id)
                        or "mathematical_program" not in self.attributes)):
                raise ValueError("0.24 softmax top-k requires its C500 public mathematical source")
            if (kind is KernelType.VECTOR and normalized_variant == "moe_topk"
                    and "source_program" in self.attributes
                    and self.attributes["source_program"] == "vllm_0_11_fp32_softmax_topk"
                    and (not HWSpec.source_contract_supported("vllm_0_11_fp32_softmax_topk", self.hardware_id)
                        or "mathematical_program" not in self.attributes)):
                raise ValueError("0.11 softmax top-k requires its explicit CUDA FP32 mathematical source")
            if (kind is KernelType.VECTOR and normalized_variant == "moe_topk"
                    and "source_program" in self.attributes
                    and self.attributes["source_program"] == "vllm_0_11_fp32_sigmoid_bias_topk"
                    and "mathematical_program" not in self.attributes):
                raise ValueError("GLM4 sigmoid top-k requires an explicit mathematical projection")
            if (kind is KernelType.VECTOR and normalized_variant == "moe_gating_topk"
                    and "source_program" in self.attributes
                    and (not HWSpec.source_contract_supported("vllm_0_18_bf16_softmax_topk", self.hardware_id)
                        or self.execution_support != "supported" or self.launch is None
                        or self.launch.algorithm != "aclnn_moe_gating_topk"
                        or self.launch.source_program is None
                        or "emit_router_output" not in self.attributes or self.attributes["emit_router_output"] is not False)):
                raise ValueError("vLLM0.18 source gating requires its bound Ascend two-output launch")
            if (kind is KernelType.VECTOR and normalized_variant == "reduce"
                    and "operation" in self.attributes and self.attributes["operation"] == "argmax"
                    and (self.hardware_id != "ascend_910b" or self.dtype != "fp32"
                         or self.launch is None and self.execution_support != "unsupported")):
                raise ValueError("native INT32 ArgMaxV2 requires its FP32 Ascend 910B launch")
            if (kind is KernelType.FLASH_ATTN and "mathematical_program" in self.attributes
                    and (self.execution_support != "unsupported" or self.launch is not None
                         or self.dtype not in ("bf16", "fp16")
                         or (normalized_variant in ("prefill", "decode") and (
                             self.attributes["fa_ksteps"] is not None
                             or self.attributes["fa_eff_mfrac"] != 1.0
                             or (self.attributes["mathematical_program"] == "gqa_softmax_v1"
                                 and "model_input_q_lens" in self.attributes and (
                                 normalized_variant != "decode"
                                 or self.attributes["graph_runtime_mode"] != "FULL"
                                 or any(q != 1 for q in self.attributes["q_lens"]))))))):
                raise ValueError("mathematical attention must not claim an actual launch")
            if (kind is KernelType.FLASH_ATTN and "mathematical_program" in self.attributes
                    and self.attributes["mathematical_program"] == "ascend_0_18_full_fia_softmax_v1"
                    and (self.hardware_id != "ascend_910b" or self.dtype != "bf16"
                        or self.attributes["causal"] is not True or self.attributes["kv_layout"] != "paged_varlen"
                        or self.attributes["kv_dist"] != "uniform")):
                raise ValueError("Ascend0.18 FULL FIA math requires its unbound BF16 910B source")
            if ((kind is KernelType.VECTOR and normalized_variant in ("gather", "rmsnorm", "add_rmsnorm", "silu", "rotary")
                    or kind is KernelType.KV_CACHE and normalized_variant == "paged_kv_cache")
                    and "mathematical_program" in self.attributes
                    and (self.launch is not None or self.execution_support != "unsupported")):
                raise ValueError("logical source math must not claim an actual launch")
            if "packed_weight_storage" in self.attributes:
                if (not HWSpec.source_contract_supported("aggregate_gpu_source_roofline", self.hardware_id)
                        or self.launch is not None or self.execution_support != "unsupported"):
                    raise ValueError("packed vector weights require the explicit unbound aggregate GPU source")
            if (kind is KernelType.GEMM and "mathematical_program" in self.attributes
                    and (self.launch is not None or self.execution_support != "unsupported")):
                raise ValueError("mathematical GEMM must not claim an actual launch")
            if (kind is KernelType.GEMM and "mathematical_program" in self.attributes
                    and self.attributes["mathematical_program"] in ("block_fp8_quantized_input_fp32_scales_v1", "batched_fp8_quantized_input_fp32_scales_v1")
                    and configured_aggregate_design(self.hardware_id) != "gpu"
                    and not HWSpec.source_contract_supported("h200_partial_source_programs", self.hardware_id)):
                raise ValueError("prequantized block-FP8 program is scoped to the declared aggregate GPU design")
            if (kind is KernelType.GEMM and "mathematical_program" in self.attributes
                    and self.attributes["mathematical_program"] in ("mxfp4_bf16_flops_bytes_v1", "mxfp4_fp8_flops_bytes_v1")
                    and configured_aggregate_design(self.hardware_id) != "fpga"):
                raise ValueError("MXFP4 plain MM program currently binds only the declared FPGA design")
            if kind is KernelType.VECTOR and normalized_variant == "vllm_attention_state_merge":
                if "cuda_merge_views" in self.attributes:
                    views = self.attributes["cuda_merge_views"]
                    if (hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.execution_support != "supported"
                            or not isinstance(views, (tuple, list)) or len(views) != 5 + int(self.attributes["output_lse"])
                            or self.attributes["mathematical_program"] != "vllm_0_30_nonempty_lse_merge_flops_bytes_v1"
                            or self.launch != source_launch_function(hardware_id, "select_loop_merge_launch")(self.shape, views)):
                        raise ValueError("packed state merge disagrees with its SM90 source")
                elif self.launch is not None or self.execution_support != "unsupported":
                    raise ValueError("mathematical attention state merge must not claim an actual launch")
            if (kind is KernelType.FLASH_ATTN and "mathematical_program" in self.attributes
                    and self.attributes["mathematical_program"] == "bf16_mla_context_empty_rows_softmax_v1"
                    and (self.launch is not None or self.execution_support != "unsupported")):
                raise ValueError("empty-row MLA context has no native launch binding")
            if (kind is KernelType.FUSED_MOE and self.variant in ("routed_experts", "kimi_k3_marlin_experts")
                    and "roofline_memory_scope" in self.attributes and self.hardware_id not in SM90_SOURCE_HARDWARE_IDS):
                raise ValueError(f"Marlin expert Roofline cache scope requires the {_sm90_source_device(hardware_id)} source contract")
            if (kind is KernelType.FUSED_MOE and "mathematical_program" in self.attributes
                    and self.attributes["mathematical_program"] == "sglang_0_5_19_fp8_fused_shared_swiglu_v1"
                    and self.hardware_id not in SM90_SOURCE_HARDWARE_IDS):
                raise ValueError(f"SGLang0.5.19 mathematical experts require the declared {_sm90_source_device(hardware_id)} source contract")
            if (kind is KernelType.FUSED_MOE and "mathematical_program" in self.attributes
                    and self.attributes["mathematical_program"] == "block_fp8_replicated_ep_swiglu_v1"):
                # Only the external-scale V3 program has the DSV3 source
                # contract. The grouped 6144-wide router supplies scaled
                # weights under the existing H200/H20 partial source program.
                if normalized_shape["hidden"] == 6144:
                    if not HWSpec.source_contract_supported("h200_partial_source_programs", self.hardware_id):
                        raise ValueError("grouped block-FP8 EP experts require the H200 source program or its H20 binding")
                elif not HWSpec.source_contract_supported("symbolic_dsv3_routed_experts", self.hardware_id):
                    raise ValueError("replicated EP mathematical experts require their unbound source contract")
            if (kind is KernelType.FUSED_MOE and "mathematical_program" in self.attributes
                    and self.attributes["mathematical_program"] == "kimi_ep_marlin_swiglu_v1"):
                if not HWSpec.source_contract_supported("kimi_ep_marlin_swiglu_math", self.hardware_id):
                    raise ValueError(f"Kimi EP mathematical experts require an unbound source contract on {hardware_id}")
                if (HWSpec.source_contract_supported("kimi_int4_partial_output_math", hardware_id)
                        and (not {"routing_source_stage", "output_is_reduced"}.issubset(self.attributes)
                            or "marlin_matrix_reference" in self.attributes or self.source_launches is not None)):
                    raise ValueError(f"Kimi INT4 math on {hardware_id} requires explicit routing and partial outputs "
                        "without a Marlin launch")
                # Explicit column projections and independently partitioned
                # expert maps carry their own validated local width. Neither
                # authorizes a native or an unmarked TP-sharded submission.
                if (normalized_shape["intermediate"] != 2048
                        and "source_projection_scope" not in self.attributes
                        and "source_expert_tensor_parallel_size" not in self.attributes
                        and not HWSpec.source_contract_supported("kimi_marlin_sharded_source_math", self.hardware_id)):
                    raise ValueError(f"Kimi TP-sharded mathematical experts lack a source contract on {self.hardware_id}")
            if (kind is KernelType.FUSED_MOE and "mathematical_program" in self.attributes
                    and self.attributes["mathematical_program"] == "dsv4_mxfp4_w4a16_swiglu_v1"
                    and configured_aggregate_design(self.hardware_id) != "gpu"
                    and not (HWSpec.source_contract_supported("h200_partial_source_programs", self.hardware_id)
                        and "source_projection_scope" in self.attributes)):
                raise ValueError("V4 TP8 mathematical experts require their declared aggregate GPU source scope")
            if (kind is KernelType.FUSED_MOE and "mathematical_program" in self.attributes
                    and (self.launch is not None or self.execution_support != "unsupported")):
                raise ValueError("mathematical experts must not claim an actual launch")
            # Whole-device estimates consume only mathematical operands.
            # Native launch and compiler references keep their device checks.
            aggregate_math = (normalized_variant.startswith("kimi_k3_") and self.execution_support == "unsupported"
                and self.launch is None and self.source_launches is None
                and HWSpec.source_contract_supported("kimi_k3_bf16_source_math", hardware_id))
            if (kind is KernelType.FLASH_ATTN and normalized_variant == "kimi_k3_nope_context_attention"
                    and (self.execution_support != "unsupported" or self.hardware_id not in SM90_SOURCE_HARDWARE_IDS)):
                raise ValueError(f"K3 context attention requires an unbound {_sm90_source_device(hardware_id)} source contract")
            if kind is KernelType.FUSED_MOE and normalized_variant == "kimi_k3_marlin_experts":
                mapped = self.attributes["expert_parallel_size"] > 1 and self.source_launches is not None
                if (mapped != modular_marlin or mapped and (not self.attributes["owned_experts"]
                        or normalized_shape["intermediate"] % 128
                        or not HWSpec.source_contract_supported("marlin_routed_expert_source_launch_binding", hardware_id))):
                    raise ValueError("K3 EP requires mapped Marlin launches with their local MXFP4 compiler inputs")
                if mapped and "model_input_shape" in self.attributes and (
                        self.attributes["graph_logical_tokens"] != normalized_shape["tokens"]
                        or self.attributes["graph_model_input_tokens"] != normalized_shape["tokens"]
                        or self.attributes["model_input_shape"] != {
                            key: value for key, value in normalized_shape.items() if key != "dtype_bytes"}):
                    raise ValueError("K3 EP mapped Marlin launches require unpadded graph operands")
                if (self.execution_support != "unsupported" or not aggregate_math
                        and self.hardware_id not in SM90_SOURCE_HARDWARE_IDS):
                    raise ValueError(f"K3 Marlin experts require unbound {_sm90_source_device(hardware_id)} source or aggregate GPU math")
            if kind is KernelType.VECTOR and normalized_variant == "dsv41_save_compress_norm":
                aggregate = ((configured_aggregate_design(hardware_id) == "gpu"
                              or hardware_id in SM90_SOURCE_HARDWARE_IDS)
                             and self.execution_support == "unsupported" and self.launch is None)
                native = (hardware_id in SM90_SOURCE_HARDWARE_IDS and self.execution_support == "supported"
                          and self.launch is not None and self.launch.execution_variant == normalized_variant)
                if not (aggregate or native):
                    raise ValueError(f"V4.1 save/compress/norm requires aggregate math or its supported {_sm90_source_device(hardware_id)} Triton launch")
            if kind is KernelType.VECTOR and normalized_variant == "kimi_k3_kda_decode":
                if self.hardware_id not in SM90_SOURCE_HARDWARE_IDS and not aggregate_math:
                    raise ValueError("KDA decode source requires H200 or H20")
                if "source_component" in self.attributes:
                    if self.execution_support != "supported":
                        raise ValueError("K3 decode requires its active SM90 Triton source")
                    if self.attributes["source_component"] == "vllm_0_30_kimi_k3_spec_decode":
                        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import select_kda_verification_stage
                        expected = select_kda_verification_stage(hardware_id, self.shape, self.dtype, self.attributes, None)
                    elif self.attributes["source_component"] == "vllm_0_30_kimi_k3_triton_decode":
                        selector = source_launch_function(hardware_id, "select_kda_decode_launch")
                        expected = selector(self.shape, self.dtype, normalized_variant, self.attributes, None)
                    else:
                        raise ValueError("K3 decode requires its active SM90 Triton source")
                    if self.launch != expected:
                        device = hardware_id.removeprefix("nvidia_").upper()
                        raise ValueError(f"K3 Triton decode requires its exact {device} launch")
                elif self.execution_support != "unsupported" or "spec_depth" in self.attributes and self.launch is not None:
                    raise ValueError("K3 supported decode requires its Triton source component")
            if kind is KernelType.VECTOR and normalized_variant == "kimi_k3_situ":
                if self.hardware_id not in SM90_SOURCE_HARDWARE_IDS and not aggregate_math:
                    raise ValueError("K3 SiTU requires H200 or H20")
                if "source_math_reference" in self.attributes:
                    select_vector_launch = source_launch_function(hardware_id, "select_vector_launch")
                    if (self.attributes["source_math_reference"] != "cuda_13_0_88_sm90_scalar_tanhf"
                            or self.execution_support != "supported"):
                        raise ValueError("K3 SiTU requires its declared scalar SM90 compiler reference")
                    expected = select_vector_launch(self.shape, self.dtype, normalized_variant,
                        {**self.attributes, "source_component": "vllm_0_30_kimi_k3_ordinary_mlp"}, None)
                    if self.launch != expected:
                        device = hardware_id.removeprefix("nvidia_").upper()
                        raise ValueError(f"K3 SiTU requires its exact {device} scalar launch")
                elif self.execution_support != "unsupported":
                    raise ValueError("K3 SiTU requires its declared scalar SM90 compiler reference")
            if (kind is KernelType.VECTOR and normalized_variant in _KDA_CHUNK_VARIANTS
                    and "source_component" in self.attributes and self.attributes["stage"] != "chunk"):
                if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.execution_support != "supported" or self.launch is None
                        or self.attributes["source_component"] != {
                            "kimi_k3_kda_prefill": "vllm_0_30_kimi_k3_triton_fresh_prefill",
                            "kimi_k3_kda_mixed": "vllm_0_30_kimi_k3_triton_mixed",
                            "kimi_k3_kda_context_prefill": "vllm_0_30_kimi_k3_triton_context_prefill"}[normalized_variant]
                        or self.launch != source_launch_function(hardware_id, "select_vector_launch")(
                            self.shape, self.dtype, normalized_variant, self.attributes, None)):
                    raise ValueError("K3 prefill outer stage requires its declared SM90 source geometry")
            elif (kind is KernelType.VECTOR and normalized_variant in _KDA_CHUNK_VARIANTS
                    and (self.execution_support != "unsupported" or self.hardware_id not in SM90_SOURCE_HARDWARE_IDS and not aggregate_math)):
                raise ValueError(f"K3 source components require an unbound {_sm90_source_device(hardware_id)} source contract")
            if kind is KernelType.VECTOR and normalized_variant == "dsv32_embed_norm" and self.hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20"):
                raise ValueError("V32 target embedding norm requires a supported NVIDIA source contract")
            if (kind is KernelType.VECTOR and normalized_variant in (
                    "dsv32_draft_argmax", "dsv32_draft_id_cast", "dsv32_draft_row_select", "dsv32_draft_buffer_copy", "dsv32_draft_token_stack", "dsv32_draft_id_scatter", "dsv32_draft_prepare_next_ids", "dsv32_draft_prepare_sample_indices", "dsv32_draft_seq_rollback", "dsv32_draft_step_metadata")
                    and (self.execution_support != "unsupported" or self.hardware_id not in SM90_SOURCE_HARDWARE_IDS)):
                raise ValueError(f"draft sampling requires an unbound {_sm90_source_device(hardware_id)} source contract")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_rejection_logits_materialize"
                    and (self.execution_support != "unsupported" or self.hardware_id not in SM90_SOURCE_HARDWARE_IDS)):
                raise ValueError(f"rejection materialization requires an unbound {_sm90_source_device(hardware_id)} source contract")
            if kind is KernelType.VECTOR and normalized_variant == "vllm_logits_gather_reorder":
                if self.launch is None and "roofline_memory_scope" in self.attributes:
                    raise ValueError("logits reorder cache scope requires the source materialized copy")
                if self.launch is not None or self.execution_support != "unsupported":
                    if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.attributes["model_execution_version"] != "vllm_0_30_0"
                            or self.execution_support != "supported" or self.launch != source_launch_function(
                                self.hardware_id, "torch213_logits_reorder_launch")(self.shape, self.dtype)):
                        raise ValueError("logits gather reorder requires its exact Torch2.13 SM90 copy launch")
                elif (self.hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20", "metax_c500", "ascend_910b") and configured_aggregate_design(self.hardware_id) != "gpu"):
                    raise ValueError("logits gather reorder requires a supported source contract")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_masked_embedding"
                    and (self.execution_support != "unsupported" or self.hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20", "metax_c500", "ascend_910b"))):
                raise ValueError("masked embedding requires an unbound CUDA-alike source contract")
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import IndexedRowsProgram, StripedCopyProgram
            independent_cast = (self.launch is not None and isinstance(self.launch.source_program, StripedCopyProgram)
                and "tensor_iterator_source" not in self.attributes
                and not self.launch.algorithm.startswith("pytorch_"))
            independent_rows = (self.launch is not None and isinstance(self.launch.source_program, IndexedRowsProgram)
                and not self.launch.algorithm.startswith("pytorch_"))
            unbound_h200_index = (self.hardware_id in SM90_SOURCE_HARDWARE_IDS
                and self.launch is None and self.execution_support == "unsupported")
            if (kind is KernelType.VECTOR and normalized_variant == "gather"
                    and "materialization_source" in self.attributes
                    and self.hardware_id != "metax_c500"):
                raise ValueError("Maca materialization source requires C500")
            if (kind is KernelType.VECTOR and normalized_variant == "gather" and "index_select_source" in self.attributes
                    and self.dtype == "fp16" and self.hardware_id != "nvidia_a800"):
                raise ValueError("Torch 2.8 FP16 embedding index_select requires the verified SM80 source")
            # A logical embedding lookup can be priced even when the physical
            # geometry would be selectable. Bound launches remain exact.
            unbound_a800_index = (self.hardware_id == "nvidia_a800"
                and self.launch is None and self.execution_support == "unsupported")
            metax024_source = (
                ("model_execution_version" in self.attributes and self.attributes["model_execution_version"] == "vllm_0_24_0")
                or ("sampling_source" in self.attributes and self.attributes["sampling_source"] in (
                    "vllm_0_24_plain_sampler_bf16", "vllm_0_24_plain_greedy_bf16"))
                or ("embedding_source" in self.attributes and self.attributes["embedding_source"] == "vllm_0_24_unquantized_tp1")
                or ("mask_program" in self.attributes and self.attributes["mask_program"] == "vllm_0_24"))
            ascend018_source = (
                ("model_execution_version" in self.attributes and self.attributes["model_execution_version"] == "vllm_0_18_0")
                or ("sampling_source" in self.attributes and self.attributes["sampling_source"] in (
                    "vllm_0_18_plain_sampler_bf16", "vllm_0_18_plain_greedy_bf16"))
                or ("embedding_source" in self.attributes and self.attributes["embedding_source"] == "vllm_0_18_unquantized_tp1"))
            if ascend018_source and (self.hardware_id != "ascend_910b" or self.launch is not None
                    or self.execution_support != "unsupported"):
                raise ValueError("vLLM0.18 source requires its unbound Ascend hardware identity")
            if (ascend018_source and normalized_variant in ("vllm_logits_row_select", "vllm_logits_gather_reorder")
                    and self.dtype != "bf16"):
                raise ValueError("vLLM0.18 ordinary logits boundary requires BF16")
            if kind is KernelType.VECTOR and "copy_dispatch" in self.attributes:
                if hardware_id != "metax_c500" or independent_cast:
                    raise ValueError("copy dispatch requires its C500 source identity")
            if metax024_source and self.hardware_id != "metax_c500":
                raise ValueError("vLLM0.24 source requires its C500 hardware identity")
            if (kind is KernelType.VECTOR and normalized_variant == "gather" and "index_select_source" in self.attributes
                    and not unbound_h200_index and not unbound_a800_index and not independent_rows):
                if hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20"):
                    raise ValueError("embedding index_select requires a verified source launch")
                physical = self.attributes["model_input_shape"] if "model_input_shape" in self.attributes else self.shape
                expected = _vector_source_launch(self, normalized_variant, shape=physical)
                if not _matches_vector_launch(self, expected):
                    raise ValueError(f"embedding index_select requires its exact {_device_model(hardware_id)} Torch 2.8 launch")
            if (kind is KernelType.VECTOR and normalized_variant == "elementwise"
                    and self.attributes["operation"] == "cast_int32_int64" and not independent_cast):
                if "tensor_iterator_source" not in self.attributes:
                    raise ValueError("INT32-to-INT64 cast requires its explicit Torch source or logical ATen source")
                source = self.attributes["tensor_iterator_source"]
                if source in ("aten_advanced_indexing_long", "aten_int32_to_int64"):
                    if self.launch is not None or self.execution_support != "unsupported":
                        raise ValueError("logical ATen integer cast requires an unbound native launch")
                else:
                    if source == "pytorch_2_4_maca_3_7_2" and hardware_id != "metax_c500":
                        raise ValueError("integer cast requires its exact C500 source-selected Torch launch")
                    if hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20", "metax_c500"):
                        raise ValueError("integer cast requires a verified source launch")
                    expected = _vector_source_launch(self, normalized_variant)
                    if source == "pytorch_2_13_sm90":
                        if self.launch != expected:
                            raise ValueError("integer cast requires its exact Torch2.13 SM90 launch")
                    elif not _matches_vector_launch(self, expected):
                        raise ValueError(f"integer cast requires its exact {_device_model(hardware_id)} source launch")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_embedding_id_widen" and not independent_cast
                    and (self.launch is not None or self.execution_support != "unsupported" or "copy_dispatch" in self.attributes)):
                if hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20", "metax_c500"):
                    raise ValueError("embedding ID widen requires a verified source launch")
                if hardware_id == "metax_c500":
                    can_bind = source_launch_function(hardware_id, "can_bind_embedding_id_widen")
                    if not can_bind(self.shape["rows"], self.attributes):
                        raise ValueError("embedding ID widen requires its exact C500 source-selected Torch launch")
                torch213 = (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and self.attributes["embedding_source"] == "vllm_0_30_unquantized_tp1")
                if torch213 and "copy_input_contiguous" not in self.attributes:
                    raise ValueError("embedding ID widen requires its contiguous Torch2.13 SM90 source launch")
                expected = _vector_source_launch(self, normalized_variant)
                if self.launch is not None or self.execution_support != "unsupported":
                    if not (self.launch == expected if torch213 else _matches_vector_launch(self, expected)):
                        raise ValueError(f"embedding ID widen requires its exact {_device_model(hardware_id)} source launch")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_plain_greedy_sample"
                    and {"source_num_compute_units", "source_max_threads_per_unit"} & set(self.attributes)
                    and not (self.hardware_id in SM90_SOURCE_HARDWARE_IDS and "stage" in self.attributes
                        and self.attributes["stage"] == "argmax"
                        and self.launch is not None)):
                raise ValueError(f"argmax source properties require its exact {_device_model(hardware_id)} launch and unbound typed-service refusal")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_plain_greedy_sample"
                    and "roofline_memory_scope" in self.attributes and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS
                        or self.launch is None or self.launch.algorithm != "pytorch_2_13_sm90_argmax_float_long")):
                raise ValueError("argmax Roofline cache scope requires the bound Torch 2.13 SM90 source")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_plain_greedy_sample" and not independent_cast
                    and (self.launch is not None or self.execution_support != "unsupported")):
                if self.hardware_id in SM90_SOURCE_HARDWARE_IDS and self.attributes["stage"] == "argmax":
                    pytorch_argmax_source_launch = source_launch_function(hardware_id, "pytorch_argmax_source_launch")
                    expected = pytorch_argmax_source_launch(self.shape, self.dtype, self.attributes)
                    native = expected.algorithm == "pytorch_2_13_sm90_argmax_float_long" and expected.grid[1] == 1
                    if (self.launch != expected or self.execution_support != ("supported" if native else "unsupported")
                            or not native and self.unsupported_reason != "typed_service_unavailable"):
                        raise ValueError(f"argmax requires its exact {_device_model(hardware_id)} launch and unbound typed-service refusal")
                elif (self.attributes["stage"] == "output_int32"
                        and hardware_id in ("nvidia_a800", "nvidia_h200", "nvidia_h20", "metax_c500")):
                    if not _matches_vector_launch(self, _vector_source_launch(self, normalized_variant)):
                        if hardware_id == "metax_c500":
                            raise ValueError("greedy output cast requires its exact C500 small-iterator launch")
                        raise ValueError(f"greedy output cast requires its exact {_device_model(hardware_id)} source launch")
                else:
                    raise ValueError(f"plain greedy sampling has no bound {self.attributes['stage']} launch on {hardware_id}")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_logits_fp32_cast"
                    and self.attributes["sampling_source"] == "vllm_0_30_symbolic_mtp_eager"
                    and (self.hardware_id != "nvidia_h200" or self.launch is None or independent_cast)):
                raise ValueError("eager MTP logits cast requires its source-selected H200 launch")
            if kind is KernelType.VECTOR and normalized_variant == "vllm_logits_fp32_cast" and not independent_cast:
                if (hardware_id in ("nvidia_a800", "nvidia_h200", "nvidia_h20")
                        and (self.launch is not None or self.execution_support != "unsupported")):
                    if not _matches_vector_launch(self, _vector_source_launch(self, normalized_variant)):
                        raise ValueError(f"target logits cast requires its exact {_device_model(hardware_id)} source launch")
                if HWSpec.source_contract_supported("pytorch_2_4_maca_logits_cast_launch", hardware_id):
                    can_bind = source_launch_function(hardware_id, "can_bind_logits_cast")
                    if can_bind(self.shape["element_count"], self.attributes):
                        expected = _vector_source_launch(self, normalized_variant)
                        if ((self.launch is not None or self.execution_support != "unsupported")
                                and not _matches_vector_launch(self, expected)):
                            raise ValueError("target logits cast requires its exact C500 source launch")
                    elif self.launch is not None or self.execution_support != "unsupported":
                        raise ValueError("C500 logits cast must remain unbound without contiguous input or explicit Copy dispatch")
                elif (self.execution_support != "unsupported" and self.hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20")) or (self.hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20", "metax_c500", "ascend_910b")
                        and configured_aggregate_design(self.hardware_id) != "gpu"):
                    raise ValueError("target logits cast requires an unbound supported source contract")
            if (kind is KernelType.VECTOR and normalized_variant == "moe_sum"
                    and "routed_weights_dtype" in self.attributes
                    and self.attributes["routed_weights_dtype"] is not None
                    and (configured_aggregate_design(self.hardware_id) != "gpu" or self.execution_support != "unsupported")):
                raise ValueError("weighted moe_sum currently binds only the declared aggregate GPU logical Roofline")
            if (kind is KernelType.VECTOR and normalized_variant in ("vllm_logits_row_select", "vllm_logits_gather_reorder")
                    and "model_execution_version" in self.attributes
                    and self.attributes["model_execution_version"] == "vllm_0_27_1"
                    and not HWSpec.source_contract_supported("vllm_0_27_1_symbolic_logits_boundary", self.hardware_id)):
                raise ValueError("DSV3 logits boundary requires its declared unbound source contract")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_logits_row_select" and not independent_rows
                    and (self.hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20", "metax_c500", "ascend_910b") and configured_aggregate_design(self.hardware_id) != "gpu")):
                raise ValueError("target logits row selection requires a supported source contract")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_logits_row_select"
                    and "mathematical_program" in self.attributes and (self.launch is not None
                        or self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.execution_support != "unsupported")):
                raise ValueError(f"the vLLM 0.30 long-index projection requires unbound {_sm90_source_device(hardware_id)} logical work")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_logits_row_select"
                    and ("torch213_index_aligned" in self.attributes or "source_dummy_run" in self.attributes)
                    and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS
                        or self.launch is None or self.execution_support != "supported")):
                raise ValueError("Torch logits indexing requires a physical H200/H20 source launch")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_logits_row_select"
                    and "disable_index_broadcast" in self.attributes and self.hardware_id != "metax_c500"):
                raise ValueError("index broadcast dispatch requires its C500 hardware identity")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_logits_row_select" and not independent_rows
                    and (self.launch is not None or self.execution_support != "unsupported")):
                if hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20", "metax_c500"):
                    raise ValueError("target row selection requires a verified source launch")
                expected = _vector_source_launch(self, normalized_variant)
                if "torch213_index_aligned" in self.attributes:
                    if self.launch != expected:
                        raise ValueError("target row selection requires its exact Torch2.13 SM90 index launch")
                elif not _matches_vector_launch(self, expected):
                    if hardware_id == "metax_c500":
                        raise ValueError("target row selection requires its exact C500 scalar indexing launch")
                    if hardware_id == "nvidia_a800":
                        raise ValueError("target row selection requires its exact A800 vLLM 0.11 vectorized launch")
                    raise ValueError(f"target row selection requires its exact {_device_model(hardware_id)} Torch2.8 SM90 launch")
            if (kind is KernelType.VECTOR and self.attributes is not None and "mathematical_program" in self.attributes
                    and self.attributes["mathematical_program"] == "vllm_0_30_dspark_typed_role_bytes_v1"
                    and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.launch is not None
                        or self.execution_support != "unsupported")):
                raise ValueError(f"DSpark typed payload is an unbound {_sm90_source_device(hardware_id)} mathematical contract")
            if kind is KernelType.VECTOR and normalized_variant == "vocab_parallel_embedding":
                if "embedding_allocator_model" in self.attributes:
                    expected = source_launch_function(self.hardware_id, "vocab_parallel_embedding_geometry")(
                        self.shape["rows"], self.shape["hidden"] * 2,
                        16, "int32", self.attributes["embedding_sms"], standalone=True)
                    if (self.hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20")
                            or self.execution_support != "supported" or self.launch != expected):
                        raise ValueError("fused vocab embedding requires the exact modeled CUDA launch")
                elif self.launch is not None or self.execution_support != "unsupported" or (self.hardware_id not in ("nvidia_a800", "nvidia_h200", "nvidia_h20")
                        and configured_aggregate_design(self.hardware_id) != "gpu"):
                    raise ValueError("vocab embedding requires an unbound NVIDIA CUDA source contract")
            if (kind is KernelType.VECTOR and normalized_variant in ("dsv32_moe_route", "kimi_moe_route")
                    and self.execution_support == "supported" and ("mathematical_program" not in self.attributes
                        or self.attributes["mathematical_program"] is None)):
                if normalized_variant == "kimi_moe_route":
                    if (not HWSpec.source_contract_supported("vllm_0_30_kimi_bf16_grouped_topk", hardware_id)
                            or self.attributes["routed_scaling_factor"] != 1.0
                            or "source_projection_scope" in self.attributes):
                        raise ValueError("Kimi routing requires its H200 BF16 source and downstream scaling")
                elif self.hardware_id not in SM90_SOURCE_HARDWARE_IDS:
                    raise ValueError("GLM routing requires its SM90 fused launch")
                expected = source_launch_function(hardware_id, "single_group_sigmoid_topk_launch")(
                    self.shape["rows"], self.shape["experts"], self.shape["topk"])
                if self.launch != replace(expected, execution_variant=normalized_variant):
                    raise ValueError(f"{normalized_variant} requires its source-selected fused launch")
            elif kind is KernelType.VECTOR and normalized_variant in ("dsv32_moe_route", "kimi_moe_route"):
                # The declared logits, bias and top-k operands carry all work
                # for an unbound mathematical route, regardless of placement.
                projection = "source_projection_scope" in self.attributes
                if projection and self.hardware_id != "nvidia_a800":
                    raise ValueError("A800 structural routing cannot claim an actual launch")
                explicit_math = ("mathematical_program" in self.attributes
                    and self.attributes["mathematical_program"] == "biased_sigmoid_topk_flops_bytes_v1")
                if (self.execution_support != "unsupported" or self.launch is not None
                        or not HWSpec.source_contract_supported("biased_sigmoid_topk_math", self.hardware_id)
                        or not (explicit_math or projection or HWSpec.source_contract_supported(
                            "h200_partial_source_programs", hardware_id))):
                    source_model = "GLM V32" if normalized_variant == "dsv32_moe_route" else "Kimi"
                    raise ValueError(f"{source_model} route requires an unbound source contract on {self.hardware_id}")
            if (kind is KernelType.VECTOR and normalized_variant == "dsv4_moe_route"
                    and ((self.hardware_id not in SM90_SOURCE_HARDWARE_IDS and configured_aggregate_design(self.hardware_id) != "gpu")
                         or (configured_aggregate_design(self.hardware_id) == "gpu" and (self.launch is not None or self.execution_support != "unsupported"))
                         or (self.execution_support == "supported"
                             and ("routing_source" not in self.attributes
                                  or self.attributes["routing_source"] is None)))):
                raise ValueError(f"V4 route requires an unbound {_sm90_source_device(hardware_id)} source contract or explicit routing source")
            if (kind is KernelType.VECTOR and normalized_variant in ("mhc_pre", "mhc_post_pre")
                    and (self.launch is not None or self.execution_support != "unsupported")):
                raise ValueError("mHC mathematical wrapper has no native launch or split claim")
            if (kind is KernelType.VECTOR
                    and normalized_variant in ("mhc_prenorm", "mhc_prenorm_broadcast")):
                if self.execution_support == "supported":
                    algorithm = None if self.launch is None else self.launch.algorithm
                    backend = (self.attributes["source_prenorm_backend"]
                               if "source_prenorm_backend" in self.attributes else None)
                    valid = ((algorithm == "vllm_0_30_sm90_deepgemm_tf32_hc_prenorm"
                              and backend == "deep_gemm")
                             or (algorithm is not None
                                 and algorithm.startswith("vllm_0_30_sm90_mhc_tilelang_prenorm_m")
                                 and backend == "tilelang"))
                    if not valid:
                        raise ValueError("mHC prenorm has an unbound launch contract or provider mismatch")
                elif self.execution_support != "unsupported":
                    raise ValueError("mHC prenorm requires an unbound launch contract")
            if (kind is KernelType.VECTOR and normalized_variant in (
                    "mhc_post", "mhc_post_prenorm", "mhc_pre_norm", "mhc_prenorm", "mhc_prenorm_broadcast")
                    and "roofline_memory_scope" in self.attributes
                    and (not HWSpec.source_contract_supported("vllm_0_30_symbolic_mhc", hardware_id)
                         or self.execution_support != "supported" or self.launch is None)):
                raise ValueError("mHC cache-scoped Roofline requires a supported SM90 source launch")
            if kind is KernelType.VECTOR and ("v4_tilelang_stage" in self.attributes or "v41_tilelang_stage" in self.attributes
                    or "delayed_pre_mix" in self.attributes or "v41_delayed_projection" in self.attributes):
                deepgemm_prenorm = (normalized_variant in ("mhc_prenorm", "mhc_prenorm_broadcast")
                    and self.launch is not None
                    and self.launch.algorithm == "vllm_0_30_sm90_deepgemm_tf32_hc_prenorm"
                    and self.attributes["source_prenorm_backend"] == "deep_gemm")
                if (not deepgemm_prenorm and
                        (not HWSpec.source_contract_supported("vllm_0_30_symbolic_mhc", hardware_id)
                         or self.execution_support != "supported"
                         or not ("v41_tilelang_stage" in self.attributes or "v4_tilelang_stage" in self.attributes))):
                    raise ValueError("mHC requires an explicit supported TileLang stage")
                if not deepgemm_prenorm:
                    source_launch_function(hardware_id, "validate_mhc_tilelang_stage")(
                        self.shape, normalized_variant, self.attributes, self.launch)
            if (kind is KernelType.VECTOR
                    and normalized_variant in ("mhc_prenorm", "mhc_prenorm_broadcast")
                    and self.launch is not None
                    and self.launch.algorithm.startswith("vllm_0_30_sm90_mhc_tilelang_prenorm_m")
                    and self.attributes["source_prenorm_backend"] == "tilelang"
                    and not ("v4_tilelang_stage" in self.attributes
                             or "v41_tilelang_stage" in self.attributes
                             or "delayed_pre_mix" in self.attributes
                             or "v41_delayed_projection" in self.attributes)):
                source_launch_function(hardware_id, "validate_mhc_tilelang_stage")(
                    self.shape, normalized_variant, self.attributes, self.launch)
            if (kind is KernelType.VECTOR
                    and normalized_variant in ("mhc_prenorm", "mhc_prenorm_broadcast")
                    and self.launch is not None
                    and self.launch.algorithm == "vllm_0_30_sm90_deepgemm_tf32_hc_prenorm"
                    and self.attributes["source_prenorm_backend"] == "deep_gemm"):
                physical = (self.attributes["model_input_shape"]
                            if "model_input_shape" in self.attributes
                            else self.shape)
                tokens = physical["element_count"] // (physical["hidden"] * physical["hc_mult"])
                source_attributes = {
                    "source_use_deep_gemm": True,
                    "source_has_deep_gemm": True,
                    "source_deepgemm_prenorm_available": True,
                    "source_deepgemm_snapshot": "vllm_0_30_cmake_pin",
                    "source_split_device0_sms": configured_static_launch_hardware(hardware_id).num_compute_units,
                }
                if "delayed_pre_mix" in self.attributes:
                    source_attributes["delayed_pre_mix"] = self.attributes["delayed_pre_mix"]
                expected, _ = source_launch_function(hardware_id, "select_mhc_prenorm_launch")(
                    tokens, physical["hidden"], physical["hc_mult"],
                    normalized_variant == "mhc_prenorm_broadcast", source_attributes,
                    configured_static_launch_hardware(hardware_id))
                expected = replace(expected, execution_variant=normalized_variant)
                if self.launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} DeepGEMM mHC prenorm requires its exact stage launch")
            if (kind is KernelType.VECTOR and normalized_variant == "mhc_post" and (
                    "mathematical_program" in self.attributes and self.attributes["mathematical_program"] == "v41_hc_weighted_collapse"
                    or self.launch is not None and self.launch.algorithm == "vllm_0_30_hc_collapse_triton")):
                supported = HWSpec.source_contract_supported("vllm_0_30_symbolic_mhc", hardware_id)
                aggregate = ((configured_aggregate_design(self.hardware_id) == "gpu" or supported)
                             and self.execution_support == "unsupported" and self.launch is None)
                native = (supported and self.execution_support == "supported"
                          and self.launch == source_launch_function(hardware_id, "select_target_vector_launch")(
                              self.shape, self.dtype, "mhc_post", self.attributes, None))
                if not (aggregate or native):
                    raise ValueError("V4.1 weighted collapse requires aggregate math or its exact SM90 Triton launch")
            if self.launch is not None:
                if self.launch.execution_variant is None:
                    raise ValueError(
                        f"{kind.value} launch requires execution_variant")
                if self.launch.execution_variant != normalized_variant:
                    raise ValueError(
                        f"{kind.value} variant {normalized_variant!r} does not "
                        "match launch execution_variant "
                        f"{self.launch.execution_variant!r}")
            object.__setattr__(self, "dtype", self.dtype.strip().lower())
            object.__setattr__(self, "variant", normalized_variant)
            if "fa3_main_text_sha256" in self.attributes and kind is not KernelType.FLASH_ATTN:
                raise ValueError("FA3 compiled main requires attention")
            normalized_attributes = None
            if kind is KernelType.VECTOR and normalized_variant == "rope":
                # Typed RoPE element work depends on the validated key-presence
                # contract.  Validate that closed attribute schema before
                # deriving the canonical active-element count; all other
                # variants retain the established shape-first boundary.
                normalized_attributes = _normalize_compute_attributes(
                    kind, normalized_variant, self.attributes,
                    normalized_shape, self.dtype.strip().lower())
            normalized_shape = _normalize_compute_shape(
                kind, normalized_variant, self.dtype.strip().lower(),
                normalized_shape,
                (normalized_attributes
                 if normalized_attributes is not None else self.attributes))
            zero_allowed = (
                kind is KernelType.SPARSE_ATTN
                and normalized_variant in (
                    "dsv4_sparse_prefill", "dsv4_sparse_decode")
                # SWA-only layers never select; C128 layers with
                # kv_len < 128 have no compressed state yet
                # (sparse_mla.py:404 num_compressed == 0).
                and (normalized_shape["compress_ratio"] in (1, 128)
                     or (normalized_shape["compress_ratio"] in (2, 4)
                         and "compressed_selection" in self.attributes
                         and self.attributes["compressed_selection"] in ("all_completed_states", "declared_causal_topk"))))
            zero_indexer_topk_allowed = (
                kind is KernelType.SPARSE_ATTN_INDEXER
                and normalized_variant == "dsv4_indexer_prefill"
                and normalized_shape["compress_ratio"] == 4
                and "context_parallel_size" in self.attributes
                and type(self.attributes["context_parallel_size"]) is int
                and self.attributes["context_parallel_size"] == 1
                and normalized_shape["kv_len"] // normalized_shape["compress_ratio"] == 0)
            zero_element_count_allowed = (
                kind is KernelType.KV_CACHE
                and (normalized_variant == "dsv4_compressed_state_cache"
                    or normalized_variant in ("dsv4_compressor_state_cache", "mla_kv_cache", "dsa_fp8_index_cache")
                    and "cache_write_semantics" in self.attributes
                    and self.attributes["cache_write_semantics"] == "all_PAD_no_store"))
            sparse_zero_kv_allowed = (kind is KernelType.FLASH_ATTN
                and normalized_variant in ("mla_decode", "combine")
                and "source_program" in self.attributes
                and self.attributes["source_program"] == "vllm_0_30_fa3_sparse_mla")
            if any(value <= 0 for name, value in normalized_shape.items()
                   if not (sparse_zero_kv_allowed and name == "kv_len" and value == 0)
                   and not ((zero_allowed or zero_indexer_topk_allowed) and name == "topk")
                   and not (zero_element_count_allowed
                            and name == "element_count")):
                raise ValueError(
                    f"compute shape dimensions must be positive: "
                    f"{normalized_shape}")
            _require_shape_fields(kind, normalized_variant, normalized_shape)
            if (kind in (KernelType.FLASH_ATTN, KernelType.EAGER_ATTN)
                    and not (
                        kind is KernelType.FLASH_ATTN
                        and normalized_variant in (
                            "mla_prefill", "mla_decode",
                            "mla_absorbed_prefill", "kimi_k3_nope_context_attention"))):
                query_heads = normalized_shape["num_query_heads"]
                kv_heads = normalized_shape["num_kv_heads"]
                if query_heads < kv_heads or query_heads % kv_heads:
                    raise ValueError(
                        f"{kind.value} num_query_heads must be an integer "
                        "multiple of num_kv_heads")
            if (kind in (KernelType.FUSED_MOE, KernelType.UNFUSED_MOE)
                    and normalized_shape["topk"] > normalized_shape["experts"]):
                raise ValueError(f"{kind.value} topk cannot exceed experts")
            if normalized_attributes is None:
                normalized_attributes = _normalize_compute_attributes(
                    kind, normalized_variant, self.attributes,
                    normalized_shape, self.dtype.strip().lower(), launch=self.launch, hardware_id=hardware_id)
            if kind is KernelType.FUSED_MOE and "source_moe_implementation" in normalized_attributes:
                from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import has_prepared_bf16_projection
                if (not has_prepared_bf16_projection(self)
                        or "routed_weight_dtype" in normalized_attributes
                        and normalized_attributes["routed_weight_dtype"] != "bf16"):
                    raise ValueError("filtered expert assignments require a compiled H200 BF16 EP2 projection")
            if prepared_alignment:
                from astermind.engine.compute.uni3sim.src.kernel.launch_config.moe_source_sm90 import source_moe_config
                from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import moe_alignment_capacity
                a, s = normalized_attributes, normalized_shape
                align = normalized_variant == "moe_align"
                routed = a["source_valid_tokens"] if "source_valid_tokens" in a else s["tokens"]
                if "graph_runtime_mode" in a and (
                        a["graph_logical_tokens"] != routed or a["graph_model_input_tokens"] != s["tokens"]
                        or any(s[name] != value for name, value in a["model_input_shape"].items())):
                    raise ValueError("prepared alignment graph rows must match the live prefix and physical shape")
                if (not HWSpec.source_contract_supported(
                        "vllm_unquantized_prepared_expert_source_recipe", hardware_id)
                        or self.dtype != "bf16" or self.launch is None
                        or self.launch.algorithm != f"vllm_0_30_sm90_source_{normalized_variant}"
                        or self.launch.grid != ((2, 1, 1) if align else self.source_count_sort_grid())
                        or self.launch.block != ((1024, 1, 1) if align else (256, 1, 1))
                        or s["experts"] <= 64 or s["experts"] % 2
                        or math.ceil(s["experts"] / 32) * 32 >= 1024
                        or "owned_experts" in a and 2 * len(a["owned_experts"]) != s["experts"]
                        or "intermediate" not in s or a["alignment_block_size"] != source_moe_config(
                            hardware_id, s["tokens"], s["experts"] // 2, s["intermediate"])[0]
                        or a["alignment_capacity"] != moe_alignment_capacity(
                            hardware_id, s["tokens"], s["topk"], s["experts"], a["alignment_block_size"])):
                    raise ValueError("prepared alignment requires H200 BF16 EP2 and the physical W1 allocation")
            if (CANN_ROTARY_MUL_HEAD_ATTRIBUTE in normalized_attributes
                    and hardware_id != "ascend_910b"):
                raise ValueError("compiled CANN rotary Mul requires Ascend 910B")
            if ("source_storage_profile" in normalized_attributes
                    and (not HWSpec.source_contract_supported("cann_fp16_dense_source_math", hardware_id)
                        or self.execution_support != "unsupported" or self.launch is not None
                        or "model_input_shape" in normalized_attributes)):
                raise ValueError("CANN FP16 normalization requires unbound, unpadded Ascend source math")
            if (kind is KernelType.FUSED_MOE and "fp8_block_size" in normalized_attributes
                    and (hardware_id != "nvidia_h200" or self.execution_support != "unsupported"
                         or self.launch is not None or self.source_launches)):
                raise ValueError("refined FP8 experts require unbound H200 source math")
            if (kind is KernelType.FUSED_MOE and normalized_variant == "routed_experts"
                    and "graph_runtime_mode" in normalized_attributes and "mathematical_program" in normalized_attributes
                    and normalized_attributes["mathematical_program"] == "block_fp8_swiglu_v1" and hardware_id != "nvidia_h200"):
                raise ValueError("source-captured block FP8 experts require H200")
            if kind is KernelType.KV_CACHE and normalized_variant == "paged_kv_cache" and "valid_token_count" in normalized_attributes:
                if (hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.dtype != "bf16" or self.execution_support != "supported"
                        or self.launch is None or self.launch.algorithm not in (
                            "vllm_0_30_sm90_source_kv_cache", "vllm_0_30_sm90_source_kvcache")
                        or self.launch.grid != (normalized_shape["seq_len"], 1, 1)
                        or self.launch.block != (min(512, normalized_shape["num_kv_heads"] * normalized_shape["head_dim"]), 1, 1)):
                    raise ValueError(f"padded KV slots require the {_sm90_source_device(hardware_id)} vLLM 0.30 BF16 physical row-copy launch")
            if (kind is KernelType.KV_CACHE and normalized_variant == "paged_kv_cache"
                    and ({"model_execution_version", "source_input_layout"} & normalized_attributes.keys()
                        or self.launch is not None and self.launch.algorithm == MACA_VLLM024_PAGED_KV_ALGORITHM)):
                if (not HWSpec.source_contract_supported(MACA_VLLM024_PAGED_KV_ALGORITHM, hardware_id)
                        or self.execution_support != "supported" or self.launch is None
                        or self.launch != source_launch_function(hardware_id, "vllm024_paged_kv_launch")(
                            normalized_shape, self.dtype, normalized_attributes)):
                    raise ValueError("C500 vLLM 0.24 KV requires its observed row geometry without instruction parameters")
            if (kind is KernelType.KV_CACHE and normalized_variant == "paged_kv_cache"
                    and "roofline_memory_scope" in normalized_attributes and self.launch is None):
                raise ValueError("paged KV cache Roofline memory scope requires a selected cache update launch")
            if kind is KernelType.KV_CACHE and normalized_variant in ("dsv4_compressor_state_cache",
                    "dsv4_compressed_state_cache", "dsv4_qnorm_rope_kv_insert"):
                scoped_fields = {"roofline_memory_scope", "ape_phase_count", "disjoint_request_page_rows"} & normalized_attributes.keys()
                if scoped_fields and not (hardware_id in SM90_SOURCE_HARDWARE_IDS and is_native_v4_cache_launch(normalized_variant, normalized_shape, self.launch)):
                    v41 = self.launch is not None and self.launch.algorithm in ("dsv41_fused_rope_kv_insert",
                        "vllm_dsv41_rope_quant_insert_triton", "vllm_dsv41_index_k_norm_rope_store_triton")
                    if hardware_id not in SM90_SOURCE_HARDWARE_IDS or not v41 or scoped_fields != {"roofline_memory_scope"}:
                        raise ValueError("V4 cache operand scope requires its native SM90 source")
            if self.launch is not None and self.launch.algorithm == MACA_INDUCTOR_LLAMA_ROTARY:
                physical = normalized_attributes["model_input_shape"] if "model_input_shape" in normalized_attributes else normalized_shape
                if (hardware_id != "metax_c500" or kind is not KernelType.VECTOR or normalized_variant != "rotary"
                        or self.launch != source_launch_function(hardware_id, "inductor_llama_rotary_launch")(physical, self.dtype)):
                    raise ValueError("C500 Inductor rotary disagrees with its selected dual-output program")
            if self.launch is not None:
                v41_store = (kind is KernelType.KV_CACHE and normalized_variant == "dsv4_compressed_state_cache"
                    and normalized_shape["compress_ratio"] in (1, 2))
                store_algorithms = ("vllm_dsv41_rope_quant_insert_triton", "vllm_dsv41_index_k_norm_rope_store_triton")
                if v41_store != (self.launch.algorithm in store_algorithms):
                    raise ValueError("V4.1 compressed store requires its source launch")
                if v41_store:
                    index = self.launch.algorithm == store_algorithms[1]
                    if (hardware_id not in SM90_SOURCE_HARDWARE_IDS or "mathematical_program" in normalized_attributes
                            or normalized_shape["state_bytes"] != (132 if index else 584)
                            or normalized_attributes["finish_stage"] != (None if index else "store")
                            or self.launch.grid != (normalized_shape["seq_len"], 1, 1)
                            or self.launch.block != (32 if index else 128, 1, 1)):
                        raise ValueError("V4.1 compressed store disagrees with source layout or CTA geometry")
            v41_insert = (self.launch is not None and self.launch.algorithm == "dsv41_fused_rope_kv_insert")
            v41_insert_bound = (kind is KernelType.KV_CACHE and normalized_variant == "dsv4_qnorm_rope_kv_insert"
                and configured_aggregate_design(hardware_id) == "gpu" and self.launch is None
                and self.execution_support == "unsupported"
                and "mathematical_program" in normalized_attributes
                and normalized_attributes["mathematical_program"] == "v41_cache_update_v1")
            if ("apply_q_norm" in normalized_attributes) != (v41_insert or v41_insert_bound):
                raise ValueError("V4.1 packed insert must bind its no-Q-norm source contract")
            if v41_insert:
                if (kind is not KernelType.KV_CACHE or normalized_variant != "dsv4_qnorm_rope_kv_insert"
                        or hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.dtype != "bf16"
                        or normalized_attributes["quantization"] != "fp8_ds_mla"
                        or "mathematical_program" in normalized_attributes):
                    raise ValueError("V4.1 SM90 packed insert requires BF16 input and a 584-byte cache record")
                rows = normalized_shape["seq_len"]
                slots = normalized_shape["padded_query_heads"] + 1
                blocks = (rows * slots + 7) // 8 if rows < 1024 else rows
                if self.launch.grid != (blocks, 1, 1) or self.launch.block != (256, 1, 1):
                    raise ValueError("V4.1 packed insert requires its eight-warp CUDA geometry")
            if (kind is KernelType.KV_CACHE and normalized_variant == "mla_kv_cache"
                    and "mathematical_program" in normalized_attributes
                    and normalized_attributes["mathematical_program"] == "bf16_mla_cache_append_v1"):
                contract = ("symbolic_mla_cache_update" if "source_projection_scope" in normalized_attributes
                    else "bf16_mla_cache_append_math")
                if (self.launch is not None or self.execution_support != "unsupported"
                        or not HWSpec.source_contract_supported(contract, hardware_id)):
                    raise ValueError(f"BF16 MLA append math requires an unbound {contract} contract on {hardware_id}")
            if (kind is KernelType.KV_CACHE and normalized_variant == "mla_kv_cache"
                    and "quantization" in normalized_attributes and (self.launch is not None
                        or self.execution_support != "unsupported"
                        or not HWSpec.source_contract_supported("h200_partial_source_programs", hardware_id))):
                raise ValueError("packed MLA append has only logical source work, without a native launch")
            if kind is KernelType.KV_CACHE and normalized_variant == "mla_kv_cache" and "mla_append_source" in normalized_attributes:
                if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.launch is None
                        or self.launch.algorithm not in ("vllm_0_11_sm90_concat_and_cache_mla",
                            "vllm_0_27_sm90_concat_and_cache_mla", "vllm_0_30_sm90_concat_and_cache_mla")
                        or (normalized_attributes["mla_append_source"] == "k31_bf16_aligned_512_64_valid_slots"
                            and self.launch.algorithm != "vllm_0_30_sm90_concat_and_cache_mla")
                        or self.launch.grid != (normalized_shape["seq_len"], 1, 1)
                        or self.launch.block != (512, 1, 1)):
                    raise ValueError("MLA append requires its native 512-thread token CTA")
            if kind is KernelType.VECTOR and normalized_variant == "elementwise":
                scalar_mul = ("source_component" in normalized_attributes
                    and normalized_attributes["source_component"] == "torch213_bf16_inplace_scalar_mul")
                if scalar_mul or self.launch is not None and self.launch.algorithm == "pytorch_2_13_sm90_scalar_mul_bf16_vec8":
                    if (not HWSpec.source_contract_supported("torch213_bf16_inplace_scalar_mul", hardware_id)
                            or self.dtype != "bf16" or normalized_shape["dtype_bytes"] != 2
                            or normalized_attributes != {"operation": "unary", "reads": 1, "writes": 1,
                                "source_component": "torch213_bf16_inplace_scalar_mul"}
                            or self.launch != source_launch_function(hardware_id,
                                "torch213_bf16_scalar_mul_geometry")(normalized_shape["element_count"])):
                        raise ValueError("Torch BF16 scalar multiply requires its complete unary iterator")
                sigmoid = ("source_component" in normalized_attributes
                    and normalized_attributes["source_component"] == "torch213_bf16_contiguous_aligned_sigmoid")
                if sigmoid and "source_projection_scope" in normalized_attributes:
                    self._validate_specification_projection()
                    if (self.dtype != "bf16" or normalized_shape["dtype_bytes"] != 2
                            or normalized_attributes["operation"] != "unary" or len(normalized_attributes) != 5
                            or normalized_attributes["reads"] != 1 or normalized_attributes["writes"] != 1):
                        raise ValueError("projected sigmoid requires an unbound BF16 unary input and output")
                elif sigmoid != (self.launch is not None and self.launch.algorithm == "pytorch_2_13_sm90_sigmoid_bf16_vec8"):
                    raise ValueError("Torch2.13 sigmoid requires its source component and launch")
                elif sigmoid:
                    if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.dtype != "bf16" or normalized_shape["dtype_bytes"] != 2
                            or normalized_attributes["operation"] != "unary" or len(normalized_attributes) != 4
                            or self.launch != source_launch_function(hardware_id, "torch213_bf16_sigmoid_geometry")(
                                normalized_shape["element_count"])):
                        raise ValueError(f"Torch2.13 sigmoid requires its exact {_sm90_source_device(hardware_id)} BF16 source geometry")
            if kind is KernelType.VECTOR and normalized_variant == "gather":
                if ("mathematical_program" in normalized_attributes
                        and normalized_attributes["mathematical_program"] == "v41_device_engram_lookup_v1"
                        and (not (configured_aggregate_design(hardware_id) == "gpu"
                                  or HWSpec.source_contract_supported("h200_partial_source_programs", hardware_id))
                             or self.launch is not None or self.execution_support != "unsupported")):
                    raise ValueError("Device Engram requires unbound whole-device Roofline")
                if self.launch is not None and self.launch.algorithm == "pytorch_2_13_sm90_int32_vector_index":

                    elements = normalized_shape["element_count"]
                    expected = {"gather_factor": 1, "index_count": elements, "index_bytes": 8,
                        "scattered": True, "materialized_output": True}
                    if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.dtype != "int32"
                            or any(normalized_attributes[name] != value for name, value in expected.items())
                            or self.launch != replace(
                                source_launch_function(hardware_id, "torch213_integer_vector_index_geometry")(
                                    elements, "int32"),
                                execution_variant="gather")):
                        raise ValueError("Torch2.13 scalar INT32 gather requires one Long ID and output per element")
                embedding = "torch213_embedding_sms" in normalized_attributes
                if embedding != (self.launch is not None and self.launch.algorithm.startswith("pytorch_2_13_sm90_embedding_")):
                    raise ValueError("Torch embedding gather requires its bound source and launch")
                if embedding:
                    if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.launch !=
                            source_launch_function(self.hardware_id, "torch213_tp1_embedding_geometry")(
                            normalized_shape["rows"], normalized_shape["hidden"], normalized_shape["source_rows"],
                            self.dtype, normalized_attributes["torch213_embedding_sms"], standalone=True)):
                        raise ValueError("Torch embedding gather requires its exact SM90 index_select geometry")
                scale_copy = "deepgemm_scale_alignment" in normalized_attributes
                torch_copy = "torch213_copy_views" in normalized_attributes
                if scale_copy != (self.launch is not None and (
                        self.launch.algorithm == "deepgemm_sm90_transpose_single_fp32_scale"
                        or self.launch.algorithm == "pytorch_2_13_sm90_strided_copy_fp32" and not torch_copy)):
                    raise ValueError("DeepGEMM scale materialization requires its source launch")
                if scale_copy:
                    if (hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.execution_support != "supported"
                            or self.launch != source_launch_function(hardware_id, "select_deepgemm_scale_alignment_launch")(
                                normalized_shape["rows"], normalized_shape["hidden"])):
                        raise ValueError("DeepGEMM scale alignment geometry disagrees with the SM90 wrapper")
                pack = "k3_context_key_heads" in normalized_attributes
                if pack != (self.launch is not None and self.launch.algorithm == "vllm_0_30_sm90_k3_mla_context_key_concat_bf16"):
                    raise ValueError("K3 context keys require their source geometry and launch together")
                if pack and (hardware_id != "nvidia_h200" or self.execution_support != "supported"
                        or self.launch != source_launch_function(hardware_id, "k3_context_key_launch")(
                            normalized_shape, self.dtype, normalized_attributes)):
                    raise ValueError("K3 context keys require the exact H200 grid and block")
                mla_gather = "mla_context_page_tokens" in normalized_attributes
                if mla_gather != (self.launch is not None and self.launch.algorithm in (
                        "vllm_0_30_sm90_mla_context_gather_bf16", "vllm_0_27_1_sm90_mla_token_gather_bf16")):
                    raise ValueError("MLA context gather requires its page metadata and source launch together")
                if mla_gather and (hardware_id != "nvidia_h200" or self.execution_support != "supported"
                        or self.launch != source_launch_function(hardware_id, "mla_context_gather_launch")(
                            normalized_shape, self.dtype, normalized_attributes)):
                    raise ValueError("MLA context gather requires exact H200 page geometry")
                if (self.launch is not None and self.launch.algorithm in (
                        "pytorch_2_13_sm90_strided_copy_bf16", "pytorch_2_13_sm90_strided_copy_fp16")
                        and not torch_copy):
                    raise ValueError("strided Torch copy requires its two complete views")
                if torch_copy:
                    if hardware_id not in SM90_SOURCE_HARDWARE_IDS:
                        raise ValueError("strided Torch copy requires an SM90 device")
                    expected = source_launch_function(hardware_id, "torch213_model_buffer_copy_launch")(
                        normalized_shape, self.dtype, normalized_attributes["torch213_copy_views"])
                    if (self.launch != expected
                            or expected is not None and expected.algorithm != f"pytorch_2_13_sm90_strided_copy_{self.dtype}"):
                        raise ValueError("strided Torch copy requires its exact SM90 geometry")
                matrix_cat = "torch213_cat_views" in normalized_attributes
                if matrix_cat != (self.launch is not None and self.launch.algorithm in (
                        "pytorch_2_13_sm90_cat_vec16_bf16", "pytorch_2_13_sm90_cat_strided_bf16")):
                    raise ValueError("Torch2.13 matrix cat view/launch mismatch")
                if matrix_cat and (hardware_id != "nvidia_h200" or self.execution_support != "supported"
                        or self.launch != source_launch_function(hardware_id, "torch213_cat_launch")(
                            normalized_shape, self.dtype, normalized_attributes)):
                    raise ValueError("Torch2.13 matrix cat requires its complete SM90 grid and block program")
                torch_cat = "torch213_mla_cat_views" in normalized_attributes
                if torch_cat != (self.launch is not None and self.launch.algorithm == "pytorch_2_13_sm90_mla_cat_strided_bf16"):
                    raise ValueError("Torch2.13 MLA cat view/launch mismatch")
                if torch_cat:
                    if (not HWSpec.source_contract_supported("pytorch_2_13_sm90_mla_cat", hardware_id)
                            or self.execution_support != "supported"
                            or self.launch != source_launch_function(hardware_id, "torch213_mla_cat_launch")(
                                normalized_shape, self.dtype, normalized_attributes)):
                        raise ValueError("Torch2.13 MLA cat requires its complete SM90 grid and block program")
                mla_concat = "mla_q_concat_views" in normalized_attributes
                if mla_concat != (self.launch is not None and self.launch.algorithm == "vllm_0_30_sm90_concat_mla_q_d512_r64"):
                    raise ValueError("concat_mla_q view/launch mismatch")
                if mla_concat:
                    if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS
                            or self.launch != source_launch_function(self.hardware_id, "concat_mla_q_launch")(
                                normalized_shape["rows"], standalone=True)):
                        raise ValueError("concat_mla_q requires its SM90 eight-warp source launch")
            if (kind is KernelType.VECTOR and "roofline_memory_scope" in normalized_attributes
                    and normalized_variant in ("vllm_attention_state_merge", "kimi_k3_moe_route", "dsv32_moe_route", "kimi_moe_route",
                                               "kimi_k3_situ", "kimi_k3_attn_res")):
                if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.launch is None or self.execution_support != "supported"
                        or normalized_variant == "vllm_attention_state_merge" and "cuda_merge_views" not in normalized_attributes
                        or normalized_variant == "dsv32_moe_route" and not self.launch.algorithm.startswith(
                            "vllm_0_30_sm90_glm_sigmoid_bias_single_group_")):
                    raise ValueError(f"source vector Roofline scope requires its bound {_sm90_source_device(hardware_id)} launch")
            if kind is KernelType.VECTOR and normalized_variant == "kimi_k3_moe_route":
                if hardware_id not in SM90_SOURCE_HARDWARE_IDS and not aggregate_math:
                    raise ValueError("K3 routing requires an SM90 source binding")
                if self.dtype != "fp32":
                    raise ValueError("K3 route requires FP32 logits")
                if "routing_source" in normalized_attributes:
                    select_route = source_launch_function(hardware_id, "select_k3_single_group_route")
                    expected = select_route(normalized_shape, self.dtype, normalized_attributes, None)
                    if self.execution_support != "supported" or self.launch != expected:
                        raise ValueError("K3 route requires its exact source launch")
                elif self.execution_support != "unsupported":
                    raise ValueError("K3 routing requires a declared fused source")
            if kind is KernelType.VECTOR and normalized_variant == "fp8_group_quant":
                from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import (
                    PER_TOKEN_GROUP_QUANT_ALGORITHM, is_deepgemm_group128_quant_launch,
                    is_full_group128_quant_launch, per_token_group_quant_geometry)
                deepgemm_quant = is_deepgemm_group128_quant_launch(self.launch, normalized_shape)
                if self.launch is not None and self.launch.algorithm == VLLM027_EXPERT_QUANT:
                    blocks, threads = per_token_group_quant_geometry(normalized_shape["element_count"])
                    if (not HWSpec.source_contract_supported("bf16_fp8_expert_source_launch_binding", hardware_id)
                            or self.dtype != "bf16" or normalized_attributes["group_size"] != 128
                            or not {"rows", "columns"}.issubset(normalized_shape) or normalized_shape["columns"] % 128
                            or normalized_shape["rows"] * normalized_shape["columns"] != normalized_shape["element_count"]
                            or self.launch.grid != (blocks, 1, 1) or self.launch.block != (threads, 1, 1)
                            or self.launch.parameters["dynamic_shared_bytes"] != threads // 16 * 256):
                        raise ValueError("0.27.1 expert quantization requires exact aligned BF16 group128 rows")
                if self.launch is not None and self.launch.algorithm in (VLLM027_GROUP_CUDA, VLLM027_GROUP_TRITON):
                    if not deepgemm_quant or not HWSpec.source_contract_supported("vllm_0_27_1_dynamic_block_fp8", hardware_id):
                        raise ValueError("0.27.1 group quantizer requires its SM90 matrix source")
                    stride = (int(self.launch.parameters["input_row_stride"]) if self.launch.algorithm == VLLM027_GROUP_TRITON
                              else normalized_shape["columns"])
                    select = source_launch_function(hardware_id, "select_vllm027_group_quant_launch")
                    if self.launch != select(normalized_shape, stride):
                        raise ValueError("0.27.1 group quantizer requires its exact CUDA or Triton launch")
                if (self.launch is not None and self.launch.algorithm == PER_TOKEN_GROUP_QUANT_ALGORITHM
                        and not is_full_group128_quant_launch(self.launch)):
                    grid, threads = per_token_group_quant_geometry(normalized_shape["element_count"])
                    if (self.dtype != "bf16" or normalized_attributes["group_size"] != 128
                            or self.launch.grid != (grid, 1, 1) or self.launch.block != (threads, 1, 1)):
                        raise ValueError("per-token BF16 group128 quantizer must match the source grid and block")
                if is_full_group128_quant_launch(self.launch) and (
                        not deepgemm_quant or self.launch.block != (256, 1, 1)
                        or self.launch.grid != (self.launch.grid_size, 1, 1)
                        or normalized_shape["element_count"] != self.launch.grid_size * 16 * 128):
                    raise ValueError("group quantization reduction requires the full SM90 16-group CTA")
                if (deepgemm_quant and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.dtype != "bf16"
                        or normalized_attributes["group_size"] != 128
                        or normalized_shape["element_count"] != normalized_shape["rows"] * normalized_shape["columns"]
                        or normalized_shape["columns"] % 128)):
                    raise ValueError(f"DeepGEMM group quantizer requires the {_sm90_source_device(hardware_id)} BF16 group128 source")
                k31 = normalized_attributes["source_program"] == "kimi_k31_fused_q_quant_weight_fold"
                if "roofline_memory_scope" in normalized_attributes and not (deepgemm_quant or k31):
                    raise ValueError("quantizer Roofline memory scope requires the row-aware DeepGEMM or Kimi source")
                if "source_projection_scope" in normalized_attributes:
                    self._validate_specification_projection()
                    if normalized_shape["rows"] % 32 or normalized_shape["columns"] != 128:
                        raise ValueError("K3.1 projected quantization requires unbound [tokens,32,128] BF16 queries")
                elif k31 != (self.launch is not None and self.launch.algorithm == "kimi_k31_fused_q_quant_weight_fold"):
                    raise ValueError("K3.1 quantization requires its exact fused launch and source")
                elif k31:
                    if (hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.execution_support != "supported"
                            or self.launch != _vector_source_launch(
                                self, normalized_variant, shape=normalized_shape, attributes=normalized_attributes)):
                        raise ValueError(f"K3.1 quantization requires its exact {_device_model(hardware_id)} launch")
                if (self.launch is not None and hardware_id in SM90_SOURCE_HARDWARE_IDS
                        and self.launch.algorithm.startswith("vllm_0_30_sm90_group128_fp8_quant_")):
                    if (not {"rows", "columns"}.issubset(normalized_shape)
                            or "group_size" not in normalized_attributes):
                        raise ValueError("vLLM 0.30 FP8 group quantization requires explicit row and column geometry")
                    source_shape = {
                        **(normalized_attributes["model_input_shape"]
                           if "model_input_shape" in normalized_attributes
                           else normalized_shape),
                        "group_size": normalized_attributes["group_size"],
                    }
                    quant_attributes = {
                        "model_execution_version": "vllm_0_30_0",
                        "source_input_layout": "contiguous_aligned_16",
                        "source_scale_layout": "row_major",
                        "source_quant_output_dtype": "fp8_e4m3",
                        "source_scale_ue8m0": "_ue8m0_" in self.launch.algorithm,
                    }
                    expected = source_launch_function(
                        hardware_id, "select_source_fp8_group_quant_launch")(
                            source_shape, self.dtype, quant_attributes, None)
                    if self.launch != expected:
                        raise ValueError(
                            "vLLM 0.30 FP8 group quantization requires its exact "
                            f"{_sm90_source_device(hardware_id)} source geometry")
                if (self.launch is not None and hardware_id in SM90_SOURCE_HARDWARE_IDS
                        and self.launch.algorithm.startswith("vllm_0_30_sm90_silu_mul_group128_fp8_quant_")):
                    if (not {"rows", "columns"}.issubset(normalized_shape)
                            or "group_size" not in normalized_attributes):
                        raise ValueError("vLLM 0.30 fused SiLU quantization requires explicit row and column geometry")
                    source_shape = {
                        **normalized_shape,
                        "group_size": normalized_attributes["group_size"],
                    }
                    expected = source_launch_function(
                        hardware_id, "select_source_fp8_silu_quant_launch")(
                            source_shape, self.dtype, {
                                "model_execution_version": "vllm_0_30_0",
                                "source_input_layout": "contiguous_aligned_16",
                                "source_scale_layout": "row_major",
                                "source_quant_output_dtype": "fp8_e4m3",
                                "source_scale_ue8m0": False,
                            }, None)
                    if self.launch != expected:
                        raise ValueError(
                            "vLLM 0.30 fused SiLU quantization requires its exact "
                            f"{_sm90_source_device(hardware_id)} source geometry")
            if kind is KernelType.KV_CACHE and normalized_variant == "dsa_fp8_index_cache":
                fused = "fused_index_key_norm" in normalized_attributes
                if "source_projection_scope" in normalized_attributes:
                    self._validate_specification_projection()
                    if type(normalized_attributes["topk_capacity"]) is not int:
                        raise TypeError("K3.1 projected top-k capacity must be an integer")
                    if normalized_attributes["cache_write_semantics"] != "append":
                        raise ValueError("K3.1 projected cache write requires an unbound live-slot append")
                elif fused != (self.launch is not None and self.launch.algorithm == "kimi_k31_fused_k_norm_quant_insert"):
                    raise ValueError("K3.1 fused cache write requires its matching source")
                elif fused and (hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.execution_support != "supported"
                        or self.launch.grid != (normalized_shape["seq_len"], 2, 1) or self.launch.block != (32, 1, 1)):
                    raise ValueError("K3.1 fused cache write requires the exact two-task launch per token on H200 or H20")
            if kind is KernelType.VECTOR and normalized_variant == "kimi_k3_attn_res" and not aggregate_math:
                if (hardware_id not in SM90_SOURCE_HARDWARE_IDS or (self.execution_support == "supported"
                        and self.launch != source_launch_function(hardware_id, "select_k3_attention_residual")(
                            normalized_shape, normalized_attributes))):
                    raise ValueError(f"K3 attention residual requires its exact {_device_model(hardware_id)} Triton source launch")
            source_marlin = (kind is KernelType.GEMM and normalized_variant == "gemm"
                and "source_marlin_w8a16" in normalized_attributes)
            if source_marlin != (self.launch is not None and self.launch.algorithm == MXFP8_MARLIN_SOURCE_ALGORITHM):
                raise ValueError("source Marlin W8A16 program requires its SM90 launch")
            if source_marlin:
                tile = self.launch.tiling
                m, n, k = (normalized_shape[name] for name in ("m", "n", "k"))
                expected_m = 8 if m <= 8 else min(64, -(-m // 16) * 16)
                if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.launch.grid[1:] != (1, 1)
                        or self.launch.block[1:] != (1, 1) or tile is None
                        or tile.pipeline_depth != 4 or tile.split_k != 1 or set(tile.tile_shape) != {"m", "n", "k"}
                        or tile.tile_shape["m"] != expected_m or (m > 64 and m % 64)
                        or n % tile.tile_shape["n"] or k % tile.tile_shape["k"]
                        or (tile.tile_shape["k"], tile.tile_shape["n"], self.launch.block[0]) not in (
                            (128, 128, 256) if expected_m <= 16 else (64, 256, 256),
                            (64, 128, 128), (128, 64, 128))):
                    raise ValueError("invalid source Marlin W8A16 CTA tile, chunk or physical grid")
            if (kind is KernelType.VECTOR and normalized_variant == "dsv4_inv_rope_fp8_quant"
                    and self.dtype == "bf16" and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS
                        or (self.launch is None and self.execution_support != "unsupported")
                        or self.launch is not None and self.launch.algorithm != "dsv41_fused_inv_rope_bf16")):
                raise ValueError(f"BF16 inverse RoPE requires the unquantized {_sm90_source_device(hardware_id)} source launch. "
                                 "Quantized inverse RoPE requires FP8 output storage.")
            legacy_vector_variants = ("rmsnorm", "add_rmsnorm", "silu", "rope")
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.cuda_vector import LEGACY_FUSED_NORM_GEOMETRY, legacy_fused_norm_geometry
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import source_norm_grid_block
            if (self.launch is not None and self.launch.algorithm == "observed_cu129_sm90_packed_bf16_silu"
                    and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or kind is not KernelType.VECTOR or self.dtype != "bf16"
                         or normalized_variant not in ("silu", "moe_act_and_mul") or self.launch.source_program is None
                         or set(self.launch.parameters) != {"source_bound_resident_ctas_per_unit"})):
                raise ValueError(f"compiled cu129 SiLU requires the {_sm90_source_device(hardware_id)} packed BF16 program and CTA resource bound")
            if (self.launch is not None and self.launch.algorithm == "observed_cu129_sm90_unmasked_bf16_sum"
                    and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or kind is not KernelType.VECTOR or self.dtype != "bf16"
                         or normalized_variant != "moe_sum" or self.launch.source_program is None
                         or set(self.launch.parameters) != {"source_bound_resident_ctas_per_unit"})):
                raise ValueError(f"compiled cu129 sum requires the {_sm90_source_device(hardware_id)} unmasked BF16 program and CTA resource bound")
            if (self.launch is not None and self.launch.algorithm == "observed_sm90_vllm_bf16_vec8_add_rmsnorm"
                    and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or kind is not KernelType.VECTOR or self.dtype != "bf16"
                         or normalized_variant != "add_rmsnorm")):
                raise ValueError(f"weighted SM90 vec8 Add-RMS requires BF16 and the {_sm90_source_device(hardware_id)} fused operator")
            if self.launch is not None and self.launch.algorithm == "vllm_0_30_sm90_v4_mtp_shared_head_rmsnorm":
                physical = normalized_attributes["model_input_shape"] if "model_input_shape" in normalized_attributes else normalized_shape
                if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or kind is not KernelType.VECTOR
                        or normalized_variant != "rmsnorm" or self.dtype != "bf16" or self.launch.parameters
                        or self.launch.grid != (physical["rows"], 1, 1) or self.launch.block != (128, 1, 1)):
                    raise ValueError("V4 MTP shared head requires the one-program-per-row SM90 Triton launch")
            if self.launch is not None and "source_weighted_norm_input_rank" in self.launch.parameters:
                physical = normalized_attributes["model_input_shape"] if "model_input_shape" in normalized_attributes else normalized_shape
                if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or kind is not KernelType.VECTOR or self.dtype != "bf16"
                        or normalized_variant != "rmsnorm" or self.launch.algorithm != "vllm_0_30_sm90_source_rmsnorm"
                        or self.launch.parameters["source_weighted_norm_input_rank"] != 3 or physical["hidden"] != 128
                        or self.launch.block != (16, 1, 1) or self.launch.grid != (physical["rows"], 1, 1)):
                    raise ValueError("SM90 weighted rank-3 RMSNorm residency requires its BF16 vec8 native launch")
            if self.launch is not None and self.launch.algorithm in (
                    "vllm_0_11_sm90_source_rmsnorm", "vllm_0_27_sm90_source_rmsnorm",
                    "vllm_0_27_sm90_source_add_rmsnorm"):
                runtime = "vllm_0_11_0" if self.launch.algorithm.startswith("vllm_0_11") else "vllm_0_27_1"
                physical = normalized_attributes["model_input_shape"] if "model_input_shape" in normalized_attributes else normalized_shape
                if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or kind is not KernelType.VECTOR
                        or self.dtype not in ("fp16", "bf16") or normalized_variant not in ("rmsnorm", "add_rmsnorm")
                        or not self.launch.algorithm.endswith("_source_" + normalized_variant)
                        or (self.launch.grid, self.launch.block) != source_norm_grid_block(physical, normalized_variant, runtime)):
                    raise ValueError(f"versioned row normalization programs require {_sm90_source_device(hardware_id)}, the source kind/variant, launch and operands")
            if (self.launch is not None and self.hardware_id in SM90_SOURCE_HARDWARE_IDS and self.dtype == "fp16"
                    and kind is KernelType.VECTOR and normalized_variant in ("rmsnorm", "add_rmsnorm")
                    and (self.launch.source_program is None or normalized_variant == "add_rmsnorm")
                    and self.launch.algorithm == f"vllm_0_30_sm90_source_{normalized_variant}"):
                from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import row_rms_program
                physical = normalized_attributes["model_input_shape"] if "model_input_shape" in normalized_attributes else normalized_shape
                grid, block = source_norm_grid_block(physical, normalized_variant, "vllm_0_30_0")
                launch = LaunchConfig(self.launch.algorithm, grid, block, execution_variant=normalized_variant)
                expected = replace(launch, source_program=row_rms_program(launch, grid[0], physical["hidden"],
                    fused=normalized_variant == "add_rmsnorm", packed=False, dtype=self.dtype))
                # Old RMSNorm descriptors may carry their own validated worker.
                # Only an exact untyped source launch can recover the native worker.
                if not _matches_vector_launch(self, expected) and self.launch.source_program is not None:
                    raise ValueError("SM90 FP16 normalization worker differs from its selected weighted row program")
            if self.launch is not None and self.launch.algorithm == LEGACY_FUSED_NORM_GEOMETRY:
                physical = normalized_attributes["model_input_shape"] if "model_input_shape" in normalized_attributes else normalized_shape
                if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or kind is not KernelType.VECTOR
                        or normalized_variant != "add_rmsnorm"
                        or self.launch != legacy_fused_norm_geometry(physical, self.dtype)):
                    raise ValueError(f"legacy fused norm geometry requires its exact {_device_model(hardware_id)} source launch")
            legacy_moe_variants = ("moe_topk", "moe_align", "moe_align_small_batch",
                                   "moe_count_and_sort", "moe_act_and_mul", "moe_sum")
            if (self.launch is not None and self.launch.algorithm in (
                    *(f"vllm_0_11_sm90_source_{variant}" for variant in legacy_vector_variants),
                    *(f"vllm_0_11_sm90_source_{variant}" for variant in legacy_moe_variants),
                    "vllm_0_11_sm90_source_kv_cache")):
                if self.hardware_id not in SM90_SOURCE_HARDWARE_IDS:
                    raise ValueError("SM90 compiled source resources require H200 or H20 hardware")
                source_attributes = {"model_execution_version": "vllm_0_11_0",
                                     "source_input_layout": "contiguous_aligned_16"}
                if (kind is KernelType.VECTOR and normalized_variant in legacy_vector_variants
                        and self.launch.algorithm == f"vllm_0_11_sm90_source_{normalized_variant}"):
                    if normalized_variant in ("add_rmsnorm", "silu"):
                        legacy_compiled_row_launch = source_launch_function(hardware_id, "legacy_compiled_row_launch")
                        physical = normalized_attributes["model_input_shape"] if "model_input_shape" in normalized_attributes else normalized_shape
                        if normalized_variant == "silu" and normalized_attributes["swiglu_limit"] is not None:
                            raise ValueError("vLLM 0.11 scalar SiLU requires an unclamped gate")
                        expected = legacy_compiled_row_launch(physical, self.dtype, normalized_variant, source_attributes)
                        expected_resources = expected.parameters
                        if not _matches_vector_launch(self, expected):
                            raise ValueError("SM90 row launch disagrees with the vLLM 0.11 fixed compiled source")
                    else:
                        select_legacy_vector_resources = source_launch_function(hardware_id, "select_legacy_vector_resources")
                        if normalized_variant == "rope":
                            source_attributes["is_neox"] = normalized_attributes["is_neox"]
                        expected_resources = select_legacy_vector_resources(normalized_shape, self.dtype,
                            normalized_variant, source_attributes)
                elif (kind is KernelType.KV_CACHE and normalized_variant == "paged_kv_cache"
                        and self.launch.algorithm == "vllm_0_11_sm90_source_kv_cache"):
                    select_legacy_vector_resources = source_launch_function(hardware_id, "select_legacy_vector_resources")
                    source_attributes["kv_cache_dtype"] = normalized_attributes["kv_cache_dtype"]
                    expected_resources = select_legacy_vector_resources(normalized_shape, self.dtype,
                        normalized_variant, source_attributes)
                elif (kind is KernelType.VECTOR and normalized_variant in legacy_moe_variants
                        and self.launch.algorithm == f"vllm_0_11_sm90_source_{normalized_variant}"):
                    select_legacy_moe_aux_resources = source_launch_function(hardware_id, "select_legacy_moe_aux_resources")
                    # This exact0.11 program binds FP32 softmax logits/INT32
                    # routed IDs. The sum's work fraction remains caller-owned.
                    source_attributes.update({"source_topk_id_dtype": "int32",
                        "source_routing": "softmax", "routing_input_dtype": "fp32"})
                    if normalized_variant == "moe_sum":
                        source_attributes["work_fraction"] = normalized_attributes["work_fraction"]
                    if normalized_variant == "moe_topk":
                        source_topk_launch = source_launch_function(hardware_id, "source_topk_launch")
                        physical = normalized_attributes["model_input_shape"] if "model_input_shape" in normalized_attributes else normalized_shape
                        expected = source_topk_launch(physical, self.dtype, source_attributes)
                        expected_resources = expected.parameters
                        if self.launch.parameters == expected_resources and not _matches_vector_launch(self, expected):
                            raise ValueError("SM90 vLLM 0.11 top-k differs from its source subgroup and FP32 programs")
                    else:
                        expected_resources = select_legacy_moe_aux_resources(normalized_shape, self.dtype,
                            normalized_variant, source_attributes)
                else:
                    raise ValueError("SM90 compiled source algorithm disagrees with kernel kind/variant")
                if dict(self.launch.parameters) != expected_resources:
                    raise ValueError("SM90 resource fields disagree with the fixed compiled source")
            fa3_attention = (kind is KernelType.FLASH_ATTN and (
                "fa3_main_text_sha256" in normalized_attributes
                or "source_program" in normalized_attributes and normalized_attributes["source_program"] in (
                    "vllm_0_30_fa3_sparse_mla", "vllm_0_30_fa3_gqa_full_decode")
                or "roofline_memory_scope" in normalized_attributes
                    and normalized_variant in ("mla_decode", "combine", "split_combine")
                or "return_softmax_lse" in normalized_attributes and (normalized_variant == "combine"
                    or normalized_variant == "mla_prefill" and normalized_attributes["return_softmax_lse"]
                    and "mathematical_program" not in normalized_attributes)))
            if fa3_metadata or fa3_attention:
                from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import validate_fa3_source_spec
                validate_fa3_source_spec(self, normalized_attributes, graph_replayed=graph_replayed_launch(self))
            if (kind is KernelType.FLASH_ATTN and "source_program" in normalized_attributes
                    and normalized_attributes["source_program"] == "ascend_0_18_full_fia_split_fuse"):
                if (self.hardware_id != "ascend_910b" or self.launch is None
                        or self.execution_support != "supported"
                        or self.launch.algorithm != ("cann_flash_attention_score:5000000000000200203"
                            if normalized_attributes["ascend_fia_prefill_no_cache"]
                            else "cann_flash_attention_score:5000000000010200203")
                        or self.launch.grid != (24, 1, 1)
                        or self.launch.source_program is not None
                        or "graph_runtime_mode" not in normalized_attributes
                        or normalized_attributes["graph_runtime_mode"] != "FULL"
                        or (normalized_attributes["kv_layout"] != "contiguous"
                            if normalized_attributes["ascend_fia_prefill_no_cache"]
                            else normalized_attributes["kv_layout"] not in ("paged", "paged_varlen"))):
                    raise ValueError("FULL FIA SplitFuse requires its source TND binding")
            if self.launch is not None and self.launch.algorithm in (
                    "vllm030_ll_bf16_dotprod", "vllm030_ll_bf16_cluster_splitk", "cublas_analytical_gemm:bf16_fp32"):
                if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or kind is not KernelType.GEMM or normalized_variant != "gemm"
                        or self.dtype != "bf16" or normalized_attributes["output_dtype"] != "fp32"):
                    raise ValueError(f"mixed BF16 GEMM launch requires its {_sm90_source_device(hardware_id)} BF16-input FP32-output contract")
                matrix = (normalized_attributes["model_input_shape"] if "model_input_shape" in normalized_attributes
                          else normalized_shape)
                b, m, n, k = (matrix[name] for name in ("b", "m", "n", "k"))
                expected = (source_launch_function(hardware_id, "_analytical_bf16_launch")(
                                b, m, n, k, "gemm", fp32_output=True)
                            if self.launch.algorithm == "cublas_analytical_gemm:bf16_fp32"
                            else source_launch_function(hardware_id, "_ll_bf16_gate_launch")(m, n, k))
                if b != 1 or self.launch != expected:
                    raise ValueError("mixed BF16 GEMM launch geometry disagrees with the declared source")
            if (kind is KernelType.GEMM
                    and normalized_attributes["output_dtype"] is not None
                    and normalized_attributes["output_dtype"] != self.dtype
                    and self.hardware_id not in SM90_SOURCE_HARDWARE_IDS
                    and not (configured_aggregate_design(self.hardware_id) == "fpga"
                        and "mathematical_program" in normalized_attributes
                        and normalized_attributes["mathematical_program"] in ("mxfp4_fp8_flops_bytes_v1", "packed_fp4_source_v1"))
                    and not (configured_aggregate_design(self.hardware_id) == "gpu" and self.launch is None
                        and self.execution_support == "unsupported")):
                if "source_projection_scope" not in normalized_attributes:
                    raise ValueError("mixed-output GEMM requires an explicit unbound source projection")
            if kind is KernelType.GEMM and "source_projection_scope" in normalized_attributes:
                scope = normalized_attributes["source_projection_scope"]
                if scope == "specification_roofline":
                    admitted = (HWSpec.source_contract_supported("bf16_fp32_specification_math", hardware_id)
                        and normalized_attributes["beta"] == 0
                        and "mathematical_program" not in normalized_attributes)
                elif scope == "vllm_0_30_glm_pcp_source_v1":
                    admitted = HWSpec.source_contract_supported("vllm_0_30_v32_target_fusion_math", hardware_id)
                else:
                    admitted = hardware_id == "nvidia_a800"
                if not admitted or self.launch is not None or self.execution_support != "unsupported":
                    raise ValueError("structural GEMM requires a matching unbound source projection")
            if (kind is KernelType.VECTOR and normalized_variant == "fp8_group_quant"
                    and normalized_attributes["input_resource"] == "buffer"
                    and (configured_aggregate_design(self.hardware_id) != "fpga" or self.launch is not None
                        or self.execution_support != "unsupported")):
                raise ValueError("FP8 A-buffer input requires unbound FPGA execution")
            if (kind is KernelType.VECTOR and normalized_variant == "fp8_group_quant"
                    and normalized_attributes["source_program"] in FP8_GROUP_QUANT_PROGRAMS):
                if (normalized_attributes["source_program"] == REFINED_FP8_MOE_QUANT and hardware_id != "nvidia_h200"
                        or not HWSpec.source_contract_supported("conditional_fp8_group_quant_source_math", self.hardware_id)
                        or self.execution_support != "unsupported" or self.launch is not None):
                    raise ValueError("conditional FP8 quantizer requires its unbound source program")
            if kind is KernelType.VECTOR and normalized_variant == "dsv4_indexer_q_rope_quant":
                if "indexer_q_backend" in normalized_attributes:
                    if (hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.execution_support != "supported"
                            or self.launch != source_launch_function(hardware_id, "indexer_q_launch")(normalized_shape["seq_len"],
                                normalized_shape["num_query_heads"], normalized_attributes["indexer_q_backend"],
                                execution_variant=normalized_variant)):
                        raise ValueError("indexer Q source profile disagrees with its SM90 launch")
                elif ((self.hardware_id not in SM90_SOURCE_HARDWARE_IDS and configured_aggregate_design(self.hardware_id) != "gpu") or self.execution_support != "unsupported" or self.launch is not None):
                    raise ValueError(f"V4 indexer Q source projection requires unbound {_sm90_source_device(hardware_id)} execution")
            if kind is KernelType.VECTOR and normalized_variant == "dsv4_moe_route":
                source_bound = normalized_attributes["routing_source"] is not None
                mathematical = "mathematical_program" in normalized_attributes
                if mathematical and (self.launch is not None or self.execution_support != "unsupported"):
                    raise ValueError("mathematical V4 routing cannot claim a native launch")
                if not mathematical and source_bound != (self.execution_support == "supported"):
                    raise ValueError("V4 routing requires a launch when execution is marked supported")
                if source_bound and not mathematical:
                    hashed = normalized_attributes["expert_id_selection"] == "hash_table"
                    expected_algorithm = ("vllm_dsv4_hash_top6_cuda_source_projection" if hashed
                                          else "vllm_dsv4_top6_triton_source_projection")
                    expected_grid = (-(-normalized_shape["rows"] // 4) if hashed
                                     else normalized_shape["rows"], 1, 1)
                    if (self.launch.algorithm != expected_algorithm
                            or self.launch.grid != expected_grid
                            or self.launch.block != (128 if hashed else 32, 1, 1)):
                        raise ValueError("V4 routing launch disagrees with source geometry")
            if kind is KernelType.VECTOR and normalized_variant == "elementwise":
                source_keys = ("pointwise_source_operation", "engram_width", "engram_query_lens", "engram_mask_stage",
                    "engram_lookback_contexts", "candidate_stage")
                source_prefixes = ("pytorch_2_13_sm90_bf16_", "vllm_0_30_engram_post_wkv", "vllm_0_30_engram_stateless_hash",
                    "pytorch_2_13_engram_mask_", "vllm_0_30_engram_gather_lookback", "v41_candidate_")
                present = [i for i, key in enumerate(source_keys) if key in normalized_attributes]
                aggregate_engram = (len(present) == 1 and source_keys[present[0]].startswith("engram_")
                    and (configured_aggregate_design(hardware_id) == "gpu"
                         or HWSpec.source_contract_supported("h200_partial_source_programs", hardware_id))
                    and self.launch is None and self.execution_support == "unsupported"
                    and "mathematical_program" not in normalized_attributes)
                if not aggregate_engram and (present or self.launch is not None and self.launch.algorithm.startswith(source_prefixes)):
                    if (len(present) != 1 or self.launch is None or self.execution_support != "supported"
                            or self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or "mathematical_program" in normalized_attributes
                            or not self.launch.algorithm.startswith(source_prefixes[present[0]])):
                        raise ValueError(f"bound pointwise source requires its corresponding supported {_sm90_source_device(hardware_id)} execution contract")
                if "pointwise_source_operation" in normalized_attributes:
                    expected = _vector_source_launch(self, normalized_variant)
                    if (self.launch != expected or self.execution_support != "supported"):
                        raise ValueError(
                            "bound pointwise source geometry requires its exact "
                            f"{_sm90_source_device(hardware_id)} launch geometry")
                if (not aggregate_engram and present
                        and source_keys[present[0]] != "pointwise_source_operation"):
                    expected = source_launch_function(hardware_id, "select_vllm030_vector_stage")(
                        normalized_shape, self.dtype, normalized_variant,
                        normalized_attributes,
                        configured_static_launch_hardware(hardware_id))
                    if self.launch != expected or self.execution_support != "supported":
                        raise ValueError(
                            "bound vLLM 0.30 pointwise source requires its exact "
                            f"{_sm90_source_device(hardware_id)} launch geometry")
            if (kind is KernelType.VECTOR and normalized_variant == "gather"
                    and "engram_lookup_layout" in normalized_attributes
                    and self.launch is not None
                    and self.launch.algorithm == "vllm_0_30_engram_uva_lookup"):
                expected = source_launch_function(hardware_id, "select_vllm030_vector_stage")(
                    normalized_shape, self.dtype, normalized_variant,
                    normalized_attributes,
                    configured_static_launch_hardware(hardware_id))
                if self.launch != expected or self.execution_support != "supported":
                    raise ValueError(
                        "bound vLLM 0.30 Engram lookup requires its exact "
                        f"{_sm90_source_device(hardware_id)} launch geometry")
            if (kind is KernelType.VECTOR
                    and not _is_kda_chunk_source(kind, normalized_variant, normalized_attributes)
                    and self.launch is not None and self.launch.algorithm in (
                    "pytorch_2_13_sm90_fill_bf16", "pytorch_2_13_sm90_fill_fp16",
                    "pytorch_2_13_sm90_fill_fp32", "pytorch_2_13_sm90_fill_int32",
                    "pytorch_2_13_sm90_fill_int64")):
                elements = normalized_shape["element_count"]
                if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or normalized_variant != "elementwise"
                        or self.launch.algorithm != f"pytorch_2_13_sm90_fill_{self.dtype.strip().lower()}"
                        or normalized_attributes["operation"] != "fill"
                        or normalized_attributes["reads"] != 0 or normalized_attributes["writes"] != 1
                        or elements >= 2**31
                        or normalized_shape["dtype_bytes"] * (elements - 1) >= 2**31 - 1
                        or self.launch.grid != (-(-elements // 1024), 1, 1)
                        or self.launch.block != (128, 1, 1)
                        or self.launch.tiling is not None or self.launch.cluster is not None
                        or dict(self.launch.parameters) != {"dynamic_shared_bytes": 0.0}):
                    raise ValueError(f"Torch2.13 SM90 fill requires its exact {_sm90_source_device(hardware_id)} source launch and complete write")
            _validate_compute_dtype_contract(
                kind,
                normalized_variant,
                self.dtype.strip().lower(),
                normalized_shape,
                normalized_attributes,
            )
            if kind is KernelType.VECTOR and normalized_variant in K3_NOPE_VARIANTS:
                if hardware_id not in SM90_SOURCE_HARDWARE_IDS and not aggregate_math:
                    raise ValueError("K3 NoPE requires H20 or H200")
                if ("source_math_reference" in normalized_attributes) != (
                        self.execution_support == "supported" and normalized_attributes["stage"] == "output_gate"):
                    raise ValueError("K3 output gate requires its declared supported compiler reference")
                if self.execution_support == "supported":
                    selector = source_launch_function(hardware_id, "select_k3_nope_launch")
                    if self.launch != selector(normalized_shape, self.dtype, normalized_variant, normalized_attributes):
                        raise ValueError("K3 NoPE requires its exact supported source stage and launch")
            if (kind is KernelType.VECTOR and normalized_variant == "vllm_masked_embedding"
                    and normalized_attributes["mask_program"] == "vllm_0_27_1"
                    and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS
                        or (normalized_attributes["stage"] == "mask_output" and self.dtype != "bf16"))):
                raise ValueError("vLLM0.27.1 masked embedding requires its unbound SM90 BF16 TP source")
            if (kind is KernelType.SPARSE_ATTN_INDEXER and normalized_variant in ("dsv4_indexer_prefill", "dsv4_indexer_decode")
                    and ("v41_logits_width" in normalized_attributes or "source_indexer_inputs" in normalized_attributes) != (self.source_launches is not None)):
                raise ValueError("V4.1 logits extent and selected launch recipe must be supplied together")
            if (kind is KernelType.SPARSE_ATTN_INDEXER and "candidate_mode" in normalized_attributes
                    and (not (configured_aggregate_design(hardware_id) == "gpu"
                            or HWSpec.source_contract_supported("multistage_attention_indexer_unbound_source_math", hardware_id))
                        or self.launch is not None or self.source_launches is not None or self.execution_support != "unsupported")):
                raise ValueError("V4.1 candidate math requires an unbound indexer source program")
            if (kind is KernelType.SPARSE_ATTN_INDEXER
                    and normalized_variant in ("dsa_indexer_prefill", "dsa_indexer_decode", "dsa_indexer_mixed")):
                bound_indexer = ("source_component" in normalized_attributes
                    and normalized_attributes["source_component"] == "vllm_0_30_sparse_attn_indexer"
                    and normalized_attributes["source_cost_model"] == "vllm_0_30_bounded_stage_roofline_v1"
                    and normalized_attributes["mathematical_program"] != "dsa_weighted_relu_specdecode_v1")
                if (bound_indexer or "source_indexer_inputs" in normalized_attributes) != (self.source_launches is not None):
                    raise ValueError("prepared DSA indexer requires its explicit selected source launches")
                if bound_indexer and not all(isinstance(stage, LaunchConfig) for _, stage in self.source_launches):
                    raise ValueError("prepared DSA indexer requires compute launch descriptors")
                if bound_indexer and normalized_variant != "dsa_indexer_prefill":
                    from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import dsa_decode_topk_source_route
                    route = dsa_decode_topk_source_route(hardware_id, self.source_launches)
                    if normalized_attributes["source_topk_route"] != route:
                        raise ValueError("DSA resource work disagrees with its selected decode TopK launch")
            if (kind is KernelType.SPARSE_ATTN_INDEXER
                    and normalized_variant in ("dsa_indexer_prefill", "dsa_indexer_decode", "dsa_indexer_mixed")
                    and normalized_attributes["mathematical_program"] is not None
                    and (self.launch is not None or self.execution_support != "unsupported")):
                raise ValueError("DSA mathematical indexer requires an unbound launch contract")
            if (kind is KernelType.SPARSE_ATTN and "packed_sparse_program" in normalized_attributes
                    and (not self.source_launches or self.launch is not None
                         or not HWSpec.source_contract_supported("vllm_0_30_glm_packed_mla", hardware_id)
                         or "glm_flashmla_launch_observation" in normalized_attributes and hardware_id != "nvidia_h200")):
                raise ValueError("packed sparse source requires its device's own GLM launch plan")
            if (kind is KernelType.SPARSE_ATTN and "sparse_tile_model" in normalized_attributes
                    and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.launch is not None
                         or self.execution_support != "unsupported" or normalized_shape["num_query_heads"] > 128
                         or (normalized_attributes["sparse_tile_model"] != "sm90_bf16_causal_window_reference"
                            and normalized_attributes["topk_capacity"] % 128))):
                raise ValueError(f"tiled BF16 sparse attention requires unbound {_sm90_source_device(hardware_id)} execution and SM90 tile geometry")
            if kind is KernelType.SPARSE_ATTN and "sparse_tile_model" in normalized_attributes:
                _validate_bound_bf16_sparse_tile_launches(self.source_launches, normalized_shape, normalized_attributes, self.variant)
            if (kind is KernelType.SPARSE_ATTN and "mathematical_program" in normalized_attributes
                    and normalized_attributes["mathematical_program"] == "vllm_0_30_dspark_swa_noncausal_softmax_v1"
                    and self.hardware_id not in SM90_SOURCE_HARDWARE_IDS):
                raise ValueError(f"DSpark sparse source math is restricted to the declared {_sm90_source_device(hardware_id)} scenario")
            if (kind is KernelType.SPARSE_ATTN and "mathematical_program" in normalized_attributes
                    and (self.launch is not None or self.execution_support != "unsupported")):
                raise ValueError("DSA mathematical prefill attention requires an unbound launch contract")
            if self.launch is None:
                object.__setattr__(
                    self, "shape", _immutable_mapping(normalized_shape))
                object.__setattr__(
                    self, "attributes", _immutable_mapping(normalized_attributes))
                return
            if (kind is KernelType.GEMM
                    and self.launch.algorithm in BLOCK_FP8_GEMM_ALGORITHMS
                    and normalized_attributes["output_dtype"] not in (None, "bf16")):
                raise ValueError("known packed block-FP8 GEMM launch requires BF16 output storage")
            if (kind is KernelType.VECTOR and self.launch.algorithm == "aclnn_moe_transpose"
                    and (normalized_variant != "moe_transpose" or self.dtype != "bf16")):
                raise ValueError("CANN routing Transpose requires BF16 routing inputs and the transpose variant")
            if (kind is KernelType.VECTOR and self.launch.algorithm == "vllm_ascend_split_qkv_rmsnorm_rope"
                    and (self.dtype != "bf16" or normalized_variant != "qkv_rmsnorm_rope" or
                         self.launch.execution_variant != normalized_variant)):
                raise ValueError("fused QKV requires its source-selected Ascend BF16 launch")
            if (kind is KernelType.GEMM
                    and not {"bf16_cooperative_tma_output", "bf16_narrow_tma_output"}.isdisjoint(self.launch.parameters)
                    and (hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.dtype != "bf16"
                         or normalized_attributes["output_dtype"] not in (None, "bf16")
                         or ("weight_dtype" in normalized_attributes
                             and normalized_attributes["weight_dtype"] != "bf16"))):
                raise ValueError(f"BF16 NVJet TMA output requires {_sm90_source_device(hardware_id)} BF16 operands and output")
            if (kind is KernelType.GEMM
                    and not BF16_NVJET_SMALL_M_SPLIT_K_SOURCES.isdisjoint(self.launch.parameters)
                    and (hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.dtype != "bf16")):
                raise ValueError(f"NVJet BF16 split-K source requires {_sm90_source_device(hardware_id)} BF16")
            if (kind is KernelType.FUSED_MOE and MACA_BF16_W1_ROUTER_PROGRAM in self.launch.parameters
                    and (hardware_id != "metax_c500" or self.dtype != "bf16")):
                raise ValueError("BF16 graph W1 router requires C500 BF16")
            if (kind is KernelType.GEMM and "mcblas_live_output_ctas" in self.launch.parameters
                    and (hardware_id != "metax_c500" or self.dtype != "bf16")):
                raise ValueError("mcBLAS guarded output tiles require C500 BF16")
            if (kind is KernelType.VECTOR and self.launch.execution_variant == "moe_reduce"
                    and self.launch.algorithm in ("pytorch_2_8_sum_out", "observed_moe_aux:moe_reduce")
                    and "registers_per_thread" in self.launch.parameters
                    and (hardware_id != "nvidia_a800" or self.dtype not in ("bf16", "fp16"))):
                raise ValueError("SM80 Torch sum resources require an A800 BF16 or FP16 reduction")
            if (kind is KernelType.FLASH_ATTN
                    and self.launch.algorithm.startswith(DENSE_FLASHMLA_PREFIXES)):
                from .launch_config.select_launch_config import source_launch_function
                validate_dense = source_launch_function(hardware_id, "validate_dense_flashmla_launch")
                validate_dense(normalized_shape, self.dtype, hardware_id, self.launch)
                normalized_launch = self.launch
            else:
                normalized_launch = _normalize_launch_parameters(
                    hardware_id, kind, normalized_shape, self.launch, normalized_attributes)
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "dsv4_mtp_input_norm"):
                if normalized_launch.algorithm != "vllm_0_30_sm90_fused_mtp_input_rmsnorm":
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} V4 MTP input norm requires "
                        "its fused source algorithm")
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = source_launch_function(
                    hardware_id, "select_vector_launch")(
                        physical, self.dtype, normalized_variant,
                        normalized_attributes,
                        configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} V4 MTP input norm launch "
                        "disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "elementwise"
                    and normalized_launch.algorithm == "pytorch_2_8_sm90_legacy_nocast"):
                from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import BlockStageProgram
                program = normalized_launch.source_program
                grouped_fields = {
                    "input_materialization", "input_outer_groups",
                    "input_rows_per_group", "input_group_stride_elements",
                    "input_row_stride_elements",
                }
                grouped = (hardware_id == "nvidia_h200"
                    and grouped_fields.issubset(normalized_attributes)
                    and normalized_attributes["input_materialization"] == (
                        "grouped_strided_to_contiguous"))
                if not grouped and (not isinstance(program, BlockStageProgram)
                        or "strides_unknown_one_cold_sector_per_scalar" not in program.limitations):
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} Torch2.8 legacy no-cast "
                        "launch has an incompatible source program")
                if grouped:
                    groups = normalized_attributes["input_outer_groups"]
                    rows = normalized_attributes["input_rows_per_group"]
                    group_stride = normalized_attributes["input_group_stride_elements"]
                    row_stride = normalized_attributes["input_row_stride_elements"]
                    source_attributes = {
                        "tensor_iterator_source": "pytorch_2_8_sm90",
                        "source_input_layout": "strided_nocast",
                        "operation": "copy", "reads": 1, "writes": 1,
                        "source_maximum_offset_bytes": DTYPE_BYTES[self.dtype] * (
                            (groups - 1) * group_stride + rows * row_stride - 1),
                    }
                    expected = source_launch_function(
                        hardware_id, "select_vector_launch")(
                            normalized_shape, self.dtype, normalized_variant,
                            source_attributes,
                            configured_static_launch_hardware(hardware_id))
                    if not _matches_vector_launch(self, expected):
                        raise ValueError(
                            "H200 Torch2.8 grouped-strided Norm copy launch "
                            "disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "silu"
                    and normalized_launch.algorithm in (
                        "vllm_0_30_sm90_silu_mul_clamp_vec1",
                        "vllm_0_30_sm90_silu_mul_clamp_vec8")):
                from .launch_config.select_launch_config import source_launch_function
                expected = source_launch_function(
                    hardware_id, "select_clamped_swiglu_launch")(
                        {"rows": normalized_shape["tok"],
                         "intermediate": normalized_shape["intermediate"]},
                        self.dtype,
                        {
                            "model_execution_version": "vllm_0_30_0",
                            "source_component": "vllm_0_30_dense_clamped_activation",
                            "source_input_layout": "contiguous_aligned_16",
                            "source_topk_ids": "none",
                            "source_expert_map": "none",
                            "source_clamp_limit": normalized_attributes["swiglu_limit"],
                        },
                        configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} clamped SwiGLU launch "
                        "disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "elementwise"
                    and normalized_launch.algorithm in (
                        "pytorch_2_11_sm90_binary_vector8",
                        "pytorch_2_13_sm90_binary_vector8")):
                from .launch_config.select_launch_config import source_launch_function
                expected = source_launch_function(
                    hardware_id, "select_vector_launch")(
                        normalized_shape,
                        self.dtype,
                        normalized_variant,
                        {
                            "tensor_iterator_source": "pytorch_2_11_sm90",
                            "source_input_layout": "contiguous_aligned_16",
                            "operation": normalized_attributes["operation"],
                            "reads": normalized_attributes["reads"],
                            "writes": normalized_attributes["writes"],
                        },
                        configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} Torch2.11 binary "
                        "launch disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "elementwise"
                    and normalized_launch.algorithm == "pytorch_2_8_sm90_legacy_nocast"):
                from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import BlockStageProgram
                program = normalized_launch.source_program
                grouped_fields = {
                    "input_materialization", "input_outer_groups",
                    "input_rows_per_group", "input_group_stride_elements",
                    "input_row_stride_elements",
                }
                grouped = (hardware_id == "nvidia_h200"
                    and grouped_fields.issubset(normalized_attributes)
                    and normalized_attributes["input_materialization"] == (
                        "grouped_strided_to_contiguous"))
                if not grouped and (not isinstance(program, BlockStageProgram)
                        or "strides_unknown_one_cold_sector_per_scalar" not in program.limitations):
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} Torch2.8 legacy no-cast "
                        "launch has an incompatible source program")
                if grouped:
                    groups = normalized_attributes["input_outer_groups"]
                    rows = normalized_attributes["input_rows_per_group"]
                    group_stride = normalized_attributes["input_group_stride_elements"]
                    row_stride = normalized_attributes["input_row_stride_elements"]
                    source_attributes = {
                        "tensor_iterator_source": "pytorch_2_8_sm90",
                        "source_input_layout": "strided_nocast",
                        "operation": "copy", "reads": 1, "writes": 1,
                        "source_maximum_offset_bytes": DTYPE_BYTES[self.dtype] * (
                            (groups - 1) * group_stride + rows * row_stride - 1),
                    }
                    expected = source_launch_function(
                        hardware_id, "select_vector_launch")(
                            normalized_shape, self.dtype, normalized_variant,
                            source_attributes,
                            configured_static_launch_hardware(hardware_id))
                    if not _matches_vector_launch(self, expected):
                        raise ValueError(
                            "H200 Torch2.8 grouped-strided Norm copy launch "
                            "disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "elementwise"
                    and normalized_launch.algorithm == "pytorch_2_8_sm90_vectorized_nocast"):
                required = {"operation", "reads", "writes"}
                if not required.issubset(normalized_attributes):
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} Torch2.8 vectorized "
                        "no-cast launch requires its typed operation arity")
                source_attributes = {
                    "tensor_iterator_source": "pytorch_2_8_sm90",
                    "source_input_layout": "contiguous_aligned_16",
                    "operation": normalized_attributes["operation"],
                    "reads": normalized_attributes["reads"],
                    "writes": normalized_attributes["writes"],
                }
                if ("tensor_iterator_source" in normalized_attributes
                        and normalized_attributes["tensor_iterator_source"] != "pytorch_2_8_sm90"
                        or "source_input_layout" in normalized_attributes
                        and normalized_attributes["source_input_layout"] != "contiguous_aligned_16"):
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} Torch2.8 vectorized "
                        "no-cast launch has an incompatible source identity")
                expected = source_launch_function(
                    hardware_id, "select_vector_launch")(
                        normalized_shape, self.dtype, normalized_variant,
                        source_attributes,
                        configured_static_launch_hardware(hardware_id))
                if not _matches_vector_launch(self, expected):
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} Torch2.8 vectorized "
                        "no-cast launch disagrees with its source selector")
            if (hardware_id == "nvidia_a800"
                    and kind is KernelType.VECTOR
                    and ((normalized_variant == "moe_reduce"
                          and normalized_launch.algorithm == "pytorch_2_8_sum_out")
                         or (normalized_variant == "moe_sum"
                             and normalized_launch.algorithm == "moe_sum"
                             and normalized_launch.source_program is not None)
                         or (normalized_variant == "silu"
                             and normalized_launch.algorithm == "silu"
                             and "warp_instructions_lower_bound"
                             in normalized_launch.parameters))):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, normalized_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    if normalized_variant in ("moe_reduce", "moe_sum"):
                        raise ValueError(
                            "A800 source-bound MoE reduction launch disagrees "
                            "with its source selector")
                    raise ValueError(
                        "A800 source-bound SiLU launch disagrees with its "
                        "source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant in ("moe_sum", "moe_act_and_mul")
                    and normalized_launch.algorithm
                    == f"vllm_0_11_sm90_source_{normalized_variant}"):
                from .launch_config.select_launch_config import select_launch_config
                source_attributes = {
                    "model_execution_version": "vllm_0_11_0",
                    "routed_weight_dtype": "bf16",
                    "source_moe_config": "bundled_or_default",
                    "source_batch_invariant": False,
                    "source_has_expert_map": False,
                    "expert_parallel_size": 1,
                    "source_input_layout": "contiguous_aligned_16",
                    "source_topk_id_dtype": "int32",
                    "source_routing": "softmax",
                    "routing_input_dtype": "fp32",
                    "source_router_renormalize": False,
                    "source_moe_chunk_size": 32768,
                }
                if normalized_variant == "moe_sum":
                    source_attributes["work_fraction"] = normalized_attributes["work_fraction"]
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} vLLM 0.11 {normalized_variant} launch "
                        "disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant in (
                        "moe_align", "moe_align_small_batch",
                        "moe_count_and_sort")
                    and normalized_launch.algorithm
                    == f"vllm_0_11_sm90_source_{normalized_variant}"):
                from .launch_config.select_launch_config import select_launch_config
                source_attributes = {
                    "model_execution_version": "vllm_0_11_0",
                    "routed_weight_dtype": "bf16",
                    "source_moe_config": "bundled_or_default",
                    "source_batch_invariant": False,
                    "source_has_expert_map": False,
                    "expert_parallel_size": 1,
                    "source_input_layout": "contiguous_aligned_16",
                    "source_topk_id_dtype": "int32",
                    "source_routing": "softmax",
                    "routing_input_dtype": "fp32",
                    "source_router_renormalize": False,
                    "source_moe_chunk_size": 32768,
                }
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} vLLM 0.11 {normalized_variant} launch "
                        "disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "rope"
                    and normalized_launch.algorithm in (
                        "vllm_0_11_sm90_source_rope",
                        "vllm_0_27_sm90_source_rope",
                        "vllm_0_30_sm90_source_rope")):
                from .launch_config.select_launch_config import select_launch_config
                runtime_by_algorithm = {
                    "vllm_0_11_sm90_source_rope": "vllm_0_11_0",
                    "vllm_0_27_sm90_source_rope": "vllm_0_27_1",
                    "vllm_0_30_sm90_source_rope": "vllm_0_30_0",
                }
                source_attributes = {
                    "model_execution_version": runtime_by_algorithm[
                        normalized_launch.algorithm],
                    "source_input_layout": "contiguous_aligned_16",
                    "is_neox": normalized_attributes["is_neox"],
                    "key_present": normalized_attributes["key_present"],
                }
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} "
                        f"{runtime_by_algorithm[normalized_launch.algorithm]} rope "
                        "launch disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant in ("rmsnorm", "add_rmsnorm")
                    and normalized_launch.algorithm
                    in (f"vllm_0_30_sm90_source_{normalized_variant}",)):
                from .launch_config.select_launch_config import select_launch_config
                source_attributes = {
                    "model_execution_version": "vllm_0_30_0",
                    "source_input_layout": "contiguous_aligned_16",
                    "source_batch_invariant": False,
                    **normalized_attributes,
                }
                if ("source_weighted_norm_input_rank" not in source_attributes
                        and "source_weighted_norm_input_rank" in normalized_launch.parameters):
                    source_attributes["source_weighted_norm_input_rank"] = int(
                        normalized_launch.parameters["source_weighted_norm_input_rank"])
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if expected.cluster is None and normalized_launch.cluster == (1, 1, 1):
                    expected = replace(expected, cluster=(1, 1, 1))
                if not normalized_launch.parameters and expected.parameters:
                    expected = replace(expected, parameters={})
                untyped_match = (
                    normalized_launch.source_program is None
                    and normalized_launch == replace(expected, source_program=None))
                if normalized_launch != expected and not untyped_match:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} vLLM 0.30 "
                        f"{normalized_variant} launch disagrees with its "
                        "source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "silu"
                    and normalized_launch.algorithm in (
                        "vllm_0_27_sm90_source_silu",
                        "vllm_0_30_sm90_source_silu")):
                from .launch_config.select_launch_config import select_launch_config
                runtime_by_algorithm = {
                    "vllm_0_27_sm90_source_silu": "vllm_0_27_1",
                    "vllm_0_30_sm90_source_silu": "vllm_0_30_0",
                }
                source_attributes = {
                    "model_execution_version": runtime_by_algorithm[
                        normalized_launch.algorithm],
                    "source_input_layout": "contiguous_aligned_16",
                }
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} "
                        f"{runtime_by_algorithm[normalized_launch.algorithm]} "
                        "silu launch disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "rotary"
                    and normalized_launch.algorithm in (
                        "vllm_0_11_sm90_source_rotary",
                        "vllm_0_27_sm90_source_rotary",
                        "vllm_0_30_sm90_source_rotary")):
                from .launch_config.select_launch_config import select_launch_config
                runtime_by_algorithm = {
                    "vllm_0_11_sm90_source_rotary": "vllm_0_11_0",
                    "vllm_0_27_sm90_source_rotary": "vllm_0_27_1",
                    "vllm_0_30_sm90_source_rotary": "vllm_0_30_0",
                }
                source_attributes = {
                    "model_execution_version": runtime_by_algorithm[
                        normalized_launch.algorithm],
                    "source_input_layout": "unit_final_stride",
                }
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} "
                        f"{runtime_by_algorithm[normalized_launch.algorithm]} "
                        "rotary launch disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "activation"
                    and normalized_launch.algorithm in (
                        "vllm_0_11_sm90_source_activation",
                        "vllm_0_27_sm90_source_activation",
                        "vllm_0_30_sm90_source_activation")):
                from .launch_config.select_launch_config import select_launch_config
                runtime_by_algorithm = {
                    "vllm_0_11_sm90_source_activation": "vllm_0_11_0",
                    "vllm_0_27_sm90_source_activation": "vllm_0_27_1",
                    "vllm_0_30_sm90_source_activation": "vllm_0_30_0",
                }
                source_attributes = {
                    "model_execution_version": runtime_by_algorithm[
                        normalized_launch.algorithm],
                    "source_input_layout": "contiguous_aligned_16",
                }
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} "
                        f"{runtime_by_algorithm[normalized_launch.algorithm]} "
                        "activation launch disagrees with its source selector")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_abs"
                    and normalized_launch.source_program is not None
                    and normalized_launch.algorithm != "aclnn_moe_abs"):
                raise ValueError(
                    "Ascend 910B CANN moe_abs source program requires its "
                    "source algorithm")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_abs"
                    and normalized_launch.algorithm == "aclnn_moe_abs"):
                # The public Abs<int32> CANN source has a fixed host tiler.
                # Reconstruct the complete typed launch here so a concrete
                # call cannot retain only a semantically valid stage program
                # while forging its AIV grid or dropping source provenance.
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "Ascend 910B CANN moe_abs launch disagrees with its "
                        "source selector")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_cast"
                    and normalized_launch.source_program is not None):
                if normalized_launch.algorithm != "aclnn_moe_cast":
                    raise ValueError(
                        "Ascend 910B CANN moe_cast source program requires "
                        "its source algorithm")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_cast"
                    and "cast_role" in normalized_attributes
                    and normalized_attributes["cast_role"] in (
                        "expert_tokens", "finalize_weights")
                    and normalized_launch.algorithm == "aclnn_moe_cast"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "Ascend 910B CANN moe_cast launch disagrees with its "
                        "source selector")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_range"
                    and normalized_launch.algorithm == "aclnn_moe_range"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "Ascend 910B CANN moe_range launch disagrees with its "
                        "source selector")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_finalize_routing"
                    and normalized_launch.algorithm
                    == "aclnn_moe_finalize_routing"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "Ascend 910B CANN moe_finalize_routing launch "
                        "disagrees with its source selector")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_init_routing"
                    and "active_num" in normalized_attributes
                    and "tokens_per_expert" in normalized_attributes
                    and normalized_launch.source_program is not None
                    and normalized_launch.algorithm != "aclnn_moe_init_routing"):
                raise ValueError(
                    "Ascend 910B CANN moe_init_routing source program "
                    "requires its source algorithm")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_init_routing"
                    and "active_num" in normalized_attributes
                    and "tokens_per_expert" in normalized_attributes
                    and normalized_launch.algorithm
                    == "aclnn_moe_init_routing"):
                from .launch_config.select_launch_config import select_launch_config
                expected = select_launch_config(
                    hardware_id, kind, normalized_shape, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "Ascend 910B CANN moe_init_routing launch disagrees "
                        "with its source selector")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant in (
                        "moe_init_routing_v2", "moe_init_routing_v3")
                    and "tokens_per_expert" in normalized_attributes
                    and "cann_tiling_key" in normalized_launch.parameters
                    and normalized_launch.source_program is not None
                    and normalized_launch.algorithm != (
                        "aclnn_" + normalized_variant)):
                raise ValueError(
                    "Ascend 910B CANN full-load routing source program "
                    "requires its source algorithm")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant in (
                        "moe_init_routing_v2", "moe_init_routing_v3")
                    and "tokens_per_expert" in normalized_attributes
                    and "cann_tiling_key" in normalized_launch.parameters
                    and normalized_launch.algorithm == (
                        "aclnn_" + normalized_variant)):
                from .launch_config.select_launch_config import select_launch_config
                expected = select_launch_config(
                    hardware_id, kind, normalized_shape, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "Ascend 910B CANN full-load routing launch "
                        "disagrees with its source selector")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant in ("rope", "rotary")
                    and not (
                        "graph_logical_tokens" in normalized_attributes
                        and "graph_model_input_tokens" in normalized_attributes
                        and normalized_attributes["graph_logical_tokens"]
                        != normalized_attributes["graph_model_input_tokens"])
                    and "source_bound_atb_bf16_rope_dag"
                    in normalized_launch.parameters
                    and normalized_launch.parameters[
                        "source_bound_atb_bf16_rope_dag"] == 1.0):
                from .launch_config.select_launch_config import select_launch_config
                expected = select_launch_config(
                    hardware_id, kind, normalized_shape, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "Ascend 910B ATB BF16 RoPE launch disagrees with its "
                        "source selector")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant in ("rmsnorm", "add_rmsnorm")
                    and not (
                        "graph_logical_tokens" in normalized_attributes
                        and "graph_model_input_tokens" in normalized_attributes
                        and normalized_attributes["graph_logical_tokens"]
                        != normalized_attributes["graph_model_input_tokens"])
                    and any(
                        name in normalized_launch.parameters
                        for name in (
                            "source_bound_rmsnorm_single_row_dag",
                            "source_bound_rmsnorm_row_group_dag",
                            "source_bound_rmsnorm_split_d_dag",
                            "source_bound_rmsnorm_merge_n_dag",
                            "source_bound_add_rmsnorm_single_n_dag",
                            "source_bound_add_rmsnorm_row_group_dag",
                            "source_bound_add_rmsnorm_split_d_dag"))):
                from .launch_config.select_launch_config import select_launch_config
                expected = select_launch_config(
                    hardware_id, kind, normalized_shape, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                unbound_grouped = (
                    "input_materialization" not in normalized_attributes
                    and "norm_merge_n_performance_flag" in normalized_launch.parameters)
                if unbound_grouped:
                    expected = replace(expected, parameters=normalized_launch.parameters)
                if normalized_launch != expected:
                    raise ValueError(
                        f"Ascend 910B CANN {normalized_variant} launch "
                        "disagrees with its source selector")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "elementwise"
                    and "source_cann_bf16_elementwise_dag"
                    in normalized_launch.parameters):
                if normalized_launch.algorithm != "aclnn_elementwise":
                    raise ValueError(
                        "Ascend 910B CANN elementwise source marker requires "
                        "its source algorithm")
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "Ascend 910B CANN elementwise launch disagrees with "
                        "its source selector")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_gating_topk"
                    and normalized_launch.source_program is not None):
                if normalized_launch.algorithm != "aclnn_moe_gating_topk":
                    raise ValueError(
                        "Ascend 910B CANN gating source program requires its "
                        "source algorithm")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_gating_topk"
                    and normalized_launch.source_program is not None
                    and "emit_router_output" in normalized_attributes
                    and normalized_attributes["emit_router_output"] is False
                    and normalized_launch.algorithm == "aclnn_moe_gating_topk"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "Ascend 910B CANN gating launch disagrees with its "
                        "source selector")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_token_unpermute"
                    and normalized_launch.source_program is None
                    and normalized_launch.algorithm
                    == "aclnn_moe_token_unpermute"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "Ascend 910B CANN token-unpermute launch disagrees "
                        "with its source selector")
            if (hardware_id == "ascend_910b"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_compute_expert_tokens"
                    and normalized_launch.algorithm
                    == "aclnn_moe_compute_expert_tokens"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "Ascend 910B CANN expert-token launch disagrees "
                        "with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "activation"
                    and normalized_launch.algorithm in (
                        "vllm_0_11_sm90_source_activation",
                        "vllm_0_27_sm90_source_activation",
                        "vllm_0_30_sm90_source_activation")):
                from .launch_config.select_launch_config import select_launch_config
                runtime_by_algorithm = {
                    "vllm_0_11_sm90_source_activation": "vllm_0_11_0",
                    "vllm_0_27_sm90_source_activation": "vllm_0_27_1",
                    "vllm_0_30_sm90_source_activation": "vllm_0_30_0",
                }
                source_attributes = {
                    "model_execution_version": runtime_by_algorithm[
                        normalized_launch.algorithm],
                    "source_input_layout": "contiguous_aligned_16",
                }
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"H200 {runtime_by_algorithm[normalized_launch.algorithm]} "
                        "activation launch disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "mla_rope"
                    and normalized_launch.algorithm in (
                        "vllm_0_11_sm90_source_mla_rope",
                        "vllm_0_27_sm90_source_mla_rope",
                        "vllm_0_30_sm90_source_mla_rope")):
                from .launch_config.select_launch_config import select_launch_config
                runtime_by_algorithm = {
                    "vllm_0_11_sm90_source_mla_rope": "vllm_0_11_0",
                    "vllm_0_27_sm90_source_mla_rope": "vllm_0_27_1",
                    "vllm_0_30_sm90_source_mla_rope": "vllm_0_30_0",
                }
                source_attributes = {
                    "model_execution_version": runtime_by_algorithm[
                        normalized_launch.algorithm],
                    "source_input_layout": "unit_final_stride",
                    "source_rope_program": "vllm_fused_rotary",
                    "rope_layout": normalized_attributes["rope_layout"],
                    "rope_type": normalized_attributes["rope_type"],
                }
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} "
                        f"{runtime_by_algorithm[normalized_launch.algorithm]} "
                        "MLA RoPE launch disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.KV_CACHE
                    and normalized_variant == "paged_kv_cache"
                    and normalized_launch.algorithm in (
                        "vllm_0_11_sm90_source_kv_cache",
                        "vllm_0_27_sm90_source_kv_cache",
                        "vllm_0_30_sm90_source_kv_cache")):
                from .launch_config.select_launch_config import select_launch_config
                runtime_by_algorithm = {
                    "vllm_0_11_sm90_source_kv_cache": "vllm_0_11_0",
                    "vllm_0_27_sm90_source_kv_cache": "vllm_0_27_1",
                    "vllm_0_30_sm90_source_kv_cache": "vllm_0_30_0",
                }
                runtime_label_by_algorithm = {
                    "vllm_0_11_sm90_source_kv_cache": "vLLM 0.11",
                    "vllm_0_27_sm90_source_kv_cache": "vLLM 0.27",
                    "vllm_0_30_sm90_source_kv_cache": "vLLM 0.30",
                }
                source_attributes = {
                    **normalized_attributes,
                    "model_execution_version": runtime_by_algorithm[
                        normalized_launch.algorithm],
                    "source_input_layout": (
                        "contiguous_aligned_16"
                        if normalized_launch.algorithm ==
                        "vllm_0_11_sm90_source_kv_cache"
                        else "unit_final_stride"),
                }
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} "
                        f"{runtime_label_by_algorithm[normalized_launch.algorithm]} "
                        "paged KV-cache launch disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_reduce"
                    and normalized_launch.algorithm
                    == "pytorch_2_8_sm90_moe_sum_out"):
                from .launch_config.select_launch_config import select_launch_config
                source_attributes = {
                    "model_execution_version": "vllm_0_11_0",
                    "routed_weight_dtype": "bf16",
                    "source_moe_config": "bundled_or_default",
                    "source_batch_invariant": False,
                    "source_has_expert_map": False,
                    "expert_parallel_size": 1,
                    "source_input_layout": "contiguous_aligned_16",
                    "source_topk_id_dtype": "int32",
                    "source_routing": "softmax",
                    "routing_input_dtype": "fp32",
                    "source_router_renormalize": False,
                    "source_moe_chunk_size": 32768,
                    "work_fraction": normalized_attributes["work_fraction"],
                }
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} PyTorch 2.8 moe_reduce launch disagrees with "
                        "its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_topk"
                    and normalized_launch.algorithm
                    == "vllm_0_30_sm90_source_moe_topk"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                matches = []
                for normalize_topk_probability in (None, False, True):
                    source_attributes = {
                        "model_execution_version": "vllm_0_30_0",
                        "source_routing": "softmax",
                        "routing_input_dtype": "bf16",
                        "source_topk_id_dtype": "int32",
                    }
                    if normalize_topk_probability is not None:
                        source_attributes["normalize_topk_probability"] = (
                            normalize_topk_probability)
                    expected = select_launch_config(
                        hardware_id, kind, physical, self.dtype,
                        normalized_variant, source_attributes,
                        hardware=configured_static_launch_hardware(hardware_id))
                    if normalized_launch == expected:
                        matches.append(expected)
                if (not matches
                        or any(candidate != matches[0] for candidate in matches)):
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} vLLM 0.30 top-k launch disagrees with its "
                        "source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_act_and_mul"
                    and normalized_launch.algorithm
                    == "vllm_0_30_sm90_source_moe_act_and_mul"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {
                        "model_execution_version": "vllm_0_30_0",
                        "source_input_layout": "contiguous_aligned_16",
                    }, hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} vLLM 0.30 moe_act_and_mul launch disagrees "
                        "with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_sum"
                    and normalized_launch.algorithm
                    == "vllm_0_30_sm90_source_moe_sum"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {
                        "model_execution_version": "vllm_0_30_0",
                        "source_input_layout": "contiguous_aligned_16",
                        "work_fraction": normalized_attributes["work_fraction"],
                    }, hardware=configured_static_launch_hardware(hardware_id))
                unmasked = (normalized_shape["hidden"] % 8 == 0
                    and replace(expected, parameters={"source_unmasked_expert_sum": 1.0}))
                if normalized_launch != expected and normalized_launch != unmasked:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} vLLM 0.30 moe_sum launch disagrees with its "
                        "source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant in (
                        "moe_align_small_batch", "moe_align",
                        "moe_count_and_sort")
                    and normalized_launch.algorithm in (
                        "vllm_0_30_sm90_source_moe_align_small_batch",
                        "vllm_0_30_sm90_source_moe_align",
                        "vllm_0_30_sm90_source_moe_count_and_sort",
                        "vllm_0_30_sm90_count_sort_valid_global_int32")):
                from .launch_config.select_launch_config import select_launch_config
                from importlib import import_module
                source_alignment_module = import_module(
                    f"astermind.engine.compute.uni3sim.src.kernel.launch_config.{hardware_id}.moe_aux_launch")
                COUNT_SORT_VALID_GLOBAL_IDS = (
                    source_alignment_module.COUNT_SORT_VALID_GLOBAL_IDS)
                source_alignment_stages = (
                    source_alignment_module.source_alignment_stages)
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                candidates = []
                if normalized_launch.algorithm == (
                        "vllm_0_30_sm90_count_sort_valid_global_int32"):
                    candidates.append({
                        "model_execution_version": "vllm_0_30_0",
                        "source_topk_id_dtype": "int32",
                        "source_topk_id_domain": COUNT_SORT_VALID_GLOBAL_IDS,
                        "source_has_expert_map": False,
                    })
                else:
                    for has_expert_map in (False, True):
                        if normalized_variant not in source_alignment_stages(
                                physical["tokens"], physical["topk"],
                                physical["experts"], has_expert_map):
                            continue
                        candidates.append({
                            "model_execution_version": "vllm_0_30_0",
                            "source_topk_id_dtype": "int32",
                            "source_has_expert_map": has_expert_map,
                        })
                matches = [
                    select_launch_config(
                        hardware_id, kind, physical, self.dtype,
                        normalized_variant, source_attributes,
                        hardware=configured_static_launch_hardware(hardware_id))
                    for source_attributes in candidates]
                if (not matches
                        or any(candidate != matches[0]
                               for candidate in matches[1:])
                        or normalized_launch != matches[0]):
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} vLLM 0.30 {normalized_variant} launch "
                        "disagrees with its source selector")
            if (hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_fill"
                    and normalized_launch.algorithm
                    == "vllm_0_30_sm90_source_moe_fill"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {
                        "model_execution_version": "vllm_0_30_0",
                        "source_topk_id_dtype": "int32",
                        "source_has_expert_map": False,
                        "fill_role": normalized_attributes["fill_role"],
                    }, hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"{_sm90_source_device(hardware_id)} vLLM 0.30 moe_fill launch disagrees with its "
                        "source selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant in ("moe_sum", "moe_act_and_mul")
                    and normalized_launch.algorithm in (
                        "pytorch_2_4_metax_bf16_sum_imcontinuous_reduce",
                        "vllm_0_24_metax_bf16_act_and_mul")
                    and normalized_launch.source_program is not None):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                source_attributes = {"launch_strategy": "observed"}
                if normalized_variant == "moe_sum":
                    source_attributes["work_fraction"] = normalized_attributes["work_fraction"]
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"C500 observed {normalized_variant} launch disagrees "
                        "with its source selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant in ("moe_silu", "moe_mul")
                    and normalized_launch.source_program is not None):
                source_algorithms = {
                    "moe_silu": "pytorch_2_4_metax_bf16_silu_elementwise",
                    "moe_mul": "pytorch_2_4_metax_bf16_mul_elementwise",
                }
                expected_algorithm = source_algorithms[normalized_variant]
                if normalized_launch.algorithm != expected_algorithm:
                    raise ValueError(
                        f"C500 {normalized_variant} source program requires "
                        "its source algorithm")
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {
                        "launch_strategy": "observed",
                        "work_fraction": normalized_attributes["work_fraction"],
                    }, hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"C500 observed {normalized_variant} launch disagrees "
                        "with its source selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_topk"
                    and normalized_launch.algorithm
                    == "vllm_0_24_metax_topk_gating_softmax"
                    and "source_program" in normalized_attributes
                    and normalized_attributes["source_program"]
                    == "vllm_0_24_bf16_softmax_topk"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                source_attributes = {
                    **normalized_attributes,
                    "launch_strategy": "observed",
                }
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, source_attributes,
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "C500 vLLM 0.24 moe_topk launch disagrees with its "
                        "source selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_routing_weight_norm"
                    and normalized_launch.algorithm
                    == "torch_metax_routing_weight_row_sum"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "C500 routing weight norm launch disagrees with its "
                        "source selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_routing_weight_scale"
                    and normalized_launch.algorithm
                    == "torch_metax_routing_weight_scale"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "C500 routing weight scale launch disagrees with its "
                        "source selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_router_logit_cast"
                    and normalized_launch.algorithm
                    == "torch_metax_router_logit_widen"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "C500 router logit cast launch disagrees with its "
                        "source selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_routed_id_widen"
                    and normalized_launch.source_program is not None
                    and normalized_launch.algorithm
                    != "torch_metax_routed_id_widen"):
                raise ValueError(
                    "C500 routed-ID widen source program requires its "
                    "source algorithm")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_routed_id_widen"
                    and normalized_launch.algorithm
                    == "torch_metax_routed_id_widen"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "C500 routed-ID widen launch disagrees with its "
                        "source selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_expert_map_lookup"
                    and normalized_launch.source_program is not None
                    and normalized_launch.algorithm
                    != "torch_metax_expert_map_lookup"):
                raise ValueError(
                    "C500 expert-map lookup source program requires its "
                    "source algorithm")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_expert_map_lookup"
                    and normalized_launch.algorithm
                    == "torch_metax_expert_map_lookup"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "C500 expert-map lookup launch disagrees with its "
                        "source selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant in ("rotary", "rope")
                    and any(
                        name in normalized_launch.parameters
                        for name in (
                            "source_metax_rope_vllm_0_9_1_abi11_program",
                            "source_metax_rope_vllm_0_8_5_abi10_program"))):
                if normalized_launch.algorithm != normalized_variant:
                    raise ValueError(
                        f"C500 {normalized_variant} source marker requires "
                        "its source algorithm")
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"C500 {normalized_variant} launch disagrees with "
                        "its source selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "rmsnorm"
                    and (normalized_launch.algorithm == "rmsnorm"
                         or "source_rmsnorm_kernel_vllm_0_8_5_maca_3_7_2"
                         in normalized_launch.parameters)):
                if normalized_launch.algorithm != "rmsnorm":
                    raise ValueError(
                        "C500 RMSNorm source marker requires its source "
                        "algorithm")
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "C500 RMSNorm launch disagrees with its source "
                        "selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "elementwise"
                    and (normalized_launch.algorithm
                         == "pytorch_2_4_metax_3_7_2_bf16_grouped_strided_copy"
                         or "source_metax_bf16_grouped_strided_copy"
                         in normalized_launch.parameters)):
                if normalized_launch.algorithm != (
                        "pytorch_2_4_metax_3_7_2_bf16_grouped_strided_copy"):
                    raise ValueError(
                        "C500 grouped-strided copy source marker requires "
                        "its source algorithm")
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "C500 grouped-strided copy launch disagrees with "
                        "its source selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.KV_CACHE
                    and normalized_variant == "paged_kv_cache"
                    and (normalized_launch.algorithm == "kv_cache"
                         or SOURCE_VECTORIZED_KV_COPY_PARAMETER
                         in normalized_launch.parameters)):
                if normalized_launch.algorithm != "kv_cache":
                    raise ValueError(
                        "C500 scalar KV source marker requires its source "
                        "algorithm")
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "C500 scalar KV launch disagrees with its source "
                        "selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_fill"
                    and normalized_launch.algorithm in (
                        "pytorch_2_4_metax_int32_fill",
                        "pytorch_2_4_metax_int32_fill_nullary_opt")):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "C500 moe_fill launch disagrees with its source "
                        "selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant in (
                        "moe_count_and_sort", "moe_align_opt_128")
                    and normalized_launch.algorithm in (
                        "torch_metax_kernel_histogram1d_routed_token_count",
                        "vllm_metax_0_24_moe_align_block_size_opt_128_expert")):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"C500 {normalized_variant} launch disagrees with "
                        "its source selector")
            if (hardware_id == "metax_c500"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_routed_id_extent"
                    and normalized_launch.algorithm
                    == "torch_metax_routed_id_extent_reduce"):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "C500 routed-ID extent launch disagrees with its "
                        "source selector")
            if (hardware_id == "nvidia_a800"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_topk"
                    and normalized_launch.source_program is not None
                    and normalized_launch.algorithm != "moe_topk"):
                raise ValueError(
                    "A800 top-k source program requires its vLLM 0.11 "
                    "source algorithm")
            if (hardware_id == "nvidia_a800"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_topk"
                    and normalized_launch.algorithm == "moe_topk"
                    and normalized_launch.source_program is not None):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "A800 vLLM 0.11 top-k launch disagrees with its "
                        "source selector")
            if (hardware_id == "nvidia_a800"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_act_and_mul"
                    and normalized_launch.source_program is not None
                    and normalized_launch.algorithm != "moe_act_and_mul"):
                raise ValueError(
                    "A800 act-and-mul source program requires its vLLM 0.11 "
                    "source algorithm")
            if (hardware_id == "nvidia_a800"
                    and kind is KernelType.VECTOR
                    and normalized_variant == "moe_act_and_mul"
                    and normalized_launch.algorithm == "moe_act_and_mul"
                    and normalized_launch.source_program is not None):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "A800 vLLM 0.11 act-and-mul launch disagrees with its "
                        "source selector")
            if (hardware_id == "nvidia_a800"
                    and kind is KernelType.VECTOR
                    and normalized_variant in (
                        "moe_align_small_batch", "moe_align",
                        "moe_count_and_sort")
                    and self.dtype in ("bf16", "fp16")
                    and normalized_launch.algorithm == normalized_variant):
                from .launch_config.select_launch_config import select_launch_config
                physical = (normalized_attributes["model_input_shape"]
                            if "model_input_shape" in normalized_attributes
                            else normalized_shape)
                expected = select_launch_config(
                    hardware_id, kind, physical, self.dtype,
                    normalized_variant, {"launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        f"A800 vLLM 0.11 {normalized_variant} launch "
                        "disagrees with its source selector")
            if (hardware_id == "nvidia_a800"
                    and kind is KernelType.FUSED_MOE
                    and normalized_variant in ("w1", "w2")
                    and normalized_launch.algorithm
                    == f"triton_fused_moe_{normalized_variant}"):
                from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import (
                    select_launch_config)
                expected = select_launch_config(
                    hardware_id, kind, normalized_shape, self.dtype,
                    normalized_variant,
                    {**normalized_attributes, "launch_strategy": "observed"},
                    hardware=configured_static_launch_hardware(hardware_id))
                if normalized_launch != expected:
                    raise ValueError(
                        "A800 FUSED_MOE grouped expert launch disagrees with "
                        "its source selector")
            deepgemm_grid = normalized_launch.algorithm == SM90_DEEPGEMM_BF16
            if (deepgemm_grid or normalized_launch.algorithm in DENSE_OGS_GEMM
                    or isinstance(normalized_launch.source_program, GpuCtaRasterProgram)
                    and normalized_launch.source_program.convention in ("ogs_m_group", "ogs_persistent")):
                if (hardware_id not in ("nvidia_a800", "nvidia_h200")
                        or (kind, normalized_variant) != (KernelType.GEMM, "gemm")
                        or self.dtype not in ("bf16", "fp16")
                        or normalized_attributes["beta"] != 0
                        or normalized_attributes["output_dtype"] not in (None, self.dtype)
                        or set(normalized_attributes) != {"beta", "output_dtype"}):
                    raise ValueError("dense OGS and DeepGEMM require unscaled homogeneous CUDA GEMM")
                if deepgemm_grid:
                    from .launch_config.select_launch_config import source_launch_function
                    if hardware_id != "nvidia_h200" or self.dtype != "bf16":
                        raise ValueError("DeepGEMM grid requires H200 BF16")
                    validate = source_launch_function(hardware_id, "validate_deepgemm_grid")
                    validate(normalized_shape, normalized_launch)
                else:
                    from .launch_config.implementation_gemm import validate_ogs_main
                    validate_ogs_main(normalized_launch, normalized_shape, self.dtype,
                                      mma_v3=hardware_id == "nvidia_h200")
            if normalized_launch.algorithm in STRIDED_PLANE_REDUCERS:
                from .launch_config.resource_gemm import validate_strided_partial_reducer
                if kind is not KernelType.VECTOR or normalized_variant != "gemm_reduce":
                    raise ValueError("row-strided split-K requires a vector reduction")
                validate_strided_partial_reducer(normalized_launch, normalized_attributes["source_gemm_shape"],
                                                 hardware_id, self.dtype, normalized_attributes["split_k"])
            if normalized_launch.algorithm in SM90_LINEAR_CLUSTER_GEMM.values():
                from .launch_config.select_launch_config import source_launch_function
                if (hardware_id != "nvidia_h200" or self.dtype not in ("fp16", "bf16")
                        or (kind, normalized_variant) != (KernelType.GEMM, "gemm")):
                    raise ValueError("linear clusters require H200 FP16 or BF16 GEMM")
                validate = source_launch_function(hardware_id, "validate_sm90_linear_cluster")
                validate(normalized_shape, self.dtype, normalized_launch)
            if normalized_launch.algorithm in MACA_PARTITIONED_GEMM:
                from .launch_config.select_launch_config import source_launch_function
                if hardware_id != "metax_c500":
                    raise ValueError(f"{hardware_id} does not implement MACA wave64 GEMM")
                if (self.dtype != "bf16"
                        or normalized_launch.source_program.dense_operand_dtype != self.dtype
                        or (kind, normalized_variant) != (KernelType.GEMM, "gemm")):
                    raise ValueError("MACA wave64 reference requires C500 BF16 GEMM")
                try:
                    validate = source_launch_function(hardware_id, "validate_maca_wave_launch")
                except NotImplementedError as error:
                    raise ValueError(f"{hardware_id} does not implement MACA wave64 GEMM") from error
                validate(
                    normalized_shape,
                    normalized_launch,
                    hardware=configured_static_launch_hardware(hardware_id),
                    hardware_id=hardware_id,
                )
            if normalized_launch.algorithm in SM80_SPLIT_REFERENCES:
                from .launch_config.select_launch_config import source_launch_function
                reducer = normalized_launch.algorithm == "sm80_vector_split_k_reduce"
                expected = (KernelType.VECTOR, "gemm_reduce") if reducer else (KernelType.GEMM, "gemm")
                allowed = ("fp16", "bf16") if normalized_launch.algorithm in SM80_BF16_REFERENCES else ("fp16",)
                if (hardware_id != "nvidia_a800" or self.dtype not in allowed or (kind, normalized_variant) != expected
                        or not reducer and normalized_launch.source_program.dense_operand_dtype != self.dtype):
                    raise ValueError("SM80 reference requires matching A800 operands and output precision")
                validate = source_launch_function(hardware_id, "validate_sm80_split_launch")
                validate(normalized_attributes["source_gemm_shape"] if reducer else normalized_shape,
                         normalized_launch, normalized_attributes["split_k"] if reducer else normalized_launch.tiling.split_k)
            if (kind is KernelType.VECTOR and normalized_variant == "gemm_reduce"
                    and normalized_launch.algorithm == "observed_gemm_aux:gemm_reduce"
                    and "registers_per_thread" in normalized_launch.parameters):
                params = normalized_launch.parameters
                if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.dtype != "bf16"
                        or normalized_launch.block != (32, 16, 1) or params["split_k_partial_bytes_per_element"] != 4
                        or (params["registers_per_thread"], params["static_shared_bytes"], params["dynamic_shared_bytes"])
                        != (32, 0, 0)):
                    raise ValueError("resource-bound reducer requires the retained SM90 BF16 resource signature")
            if (kind is KernelType.VECTOR and self.hardware_id in SM90_SOURCE_HARDWARE_IDS
                    and normalized_variant == "dsv4_inv_rope_fp8_quant"
                    and normalized_launch.algorithm == "dsv4_fused_inv_rope_fp8_quant_analytical"):
                aligned_rows = -(-normalized_shape["seq_len"] // 4) * 4
                if (normalized_launch.grid != (aligned_rows, normalized_shape["num_query_heads"], 1)
                        or normalized_launch.block != (32, 1, 1)):
                    raise ValueError(f"{_sm90_source_device(hardware_id)} inverse RoPE launch must include padded scale rows and one warp")
            if kind is KernelType.VECTOR and normalized_variant == "dsv4_inv_rope_fp8_quant":
                if (normalized_launch.algorithm == "dsv41_fused_inv_rope_bf16") != (self.dtype == "bf16"):
                    raise ValueError("inverse RoPE algorithm and output precision disagree")
                if self.dtype == "bf16" and (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS
                        or normalized_launch.grid != (normalized_shape["seq_len"], normalized_shape["num_query_heads"], 1)
                        or normalized_launch.block != (32, 1, 1)):
                    raise ValueError(f"{_sm90_source_device(hardware_id)} BF16 inverse RoPE requires one warp per live token/head")
            if (kind is KernelType.VECTOR
                    and normalized_variant == "moe_swiglu"):
                if hardware_id != "ascend_910b":
                    raise ValueError("VECTOR/moe_swiglu source launch requires ascend_910b BF16")
                validate = source_launch_function(hardware_id, "validate_cann_moe_swiglu_launch")
                validate(
                    hardware_id,
                    self.dtype.strip().lower(),
                    normalized_shape,
                    normalized_attributes,
                    normalized_launch,
                )
            if (kind is KernelType.VECTOR
                    and "cann_rmsnorm_rstd_transfer_bytes"
                    in normalized_launch.parameters
                    and (hardware_id != "ascend_910b"
                         or self.dtype.strip().lower() != "bf16"
                         or normalized_variant != "rmsnorm")):
                raise ValueError(
                    "CANN RMSNorm rstd transfer geometry requires "
                    "ascend_910b BF16 RMSNorm")
            if (kind is KernelType.VECTOR
                    and "source_bound_atb_bf16_rope_dag"
                    in normalized_launch.parameters):
                if hardware_id != "ascend_910b" or self.dtype != "bf16":
                    raise ValueError(
                        "VECTOR ATB BF16 RoPE DAG requires ascend_910b BF16")
                if (normalized_variant == "rope"
                        and (not normalized_attributes["is_neox"]
                             or not normalized_attributes["key_present"])):
                    raise ValueError(
                        "VECTOR ATB BF16 RoPE DAG requires NeoX Q+K "
                        "semantics")
            if (kind in (KernelType.VECTOR, KernelType.KV_CACHE)
                    and any(parameter in normalized_launch.parameters for parameter in (
                        SOURCE_BOUND_MEMORY_DEPENDENCY_TASK_PARAMETER,
                        SOURCE_BOUND_TENSOR_ITERATOR_COPY_TASK_PARAMETER,
                    ))):
                from astermind.engine.compute.uni3sim.src.kernel.launch_config.cuda_vector import validate_source_bound_vector_launch
                source_launch_shape = normalized_shape
                if "model_input_shape" in normalized_attributes:
                    source_launch_shape = normalized_attributes[
                        "model_input_shape"]
                validate_source_bound_vector_launch(
                    hardware_id,
                    self.dtype.strip().lower(),
                    normalized_variant,
                    source_launch_shape,
                    normalized_attributes,
                    normalized_launch,
                )
            if (kind is KernelType.VECTOR
                    and normalized_variant in (
                        "elementwise", "elementwise_pytorch_vec4")
                    and "lowered_vector_operations"
                    in normalized_launch.parameters
                    and normalized_attributes["operation"]
                    not in ("add", "mul")):
                raise ValueError(
                    "VECTOR/elementwise lowered_vector_operations requires "
                    "the source-closed add or mul operation")
            physical_algorithm = canonical_physical_algorithm(
                hardware_id,
                kind,
                normalized_variant,
                normalized_launch.algorithm,
            )
            if physical_algorithm != normalized_launch.algorithm:
                normalized_launch = replace(
                    normalized_launch, algorithm=physical_algorithm)
            object.__setattr__(self, "shape", _immutable_mapping(normalized_shape))
            object.__setattr__(
                self, "attributes", _immutable_mapping(normalized_attributes))
            object.__setattr__(self, "launch", normalized_launch)
            if kind is KernelType.GEMM and "roofline_memory_scope" in self.attributes:
                from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import has_gpu_nonsplit_gemm_abi
                packed = (hardware_id in SM90_SOURCE_HARDWARE_IDS and self.dtype == "bf16"
                    and normalized_launch.algorithm in (*BLOCK_FP8_GEMM_ALGORITHMS, MXFP8_MARLIN_ALGORITHM, MXFP8_MARLIN_SOURCE_ALGORITHM))
                plain = (self.dtype in ("bf16", "fp16") and self.attributes["beta"] == 0
                    and has_gpu_nonsplit_gemm_abi(self))
                if not (plain or packed):
                    raise ValueError("explicit GEMM Roofline memory scope requires a bound GPU matrix operand interface")
        elif kind in transfer_kinds:
            if self.execution_support != "supported":
                raise ValueError(
                    f"{kind.value} transfer cannot be declared unsupported")
            if self.transfer is None:
                raise ValueError(f"{kind.value} requires physical transfer configuration")
            if self.launch is not None:
                raise ValueError(f"{kind.value} does not use GPU launch geometry")
            if (self.shape or self.dtype is not None or self.variant is not None
                    or self.attributes):
                raise ValueError(
                    f"{kind.value} accepts only PhysicalTransferConfig fields")
            if self.transfer.cuda_graph_replayed and (kind is not KernelType.COMMUNICATION or hardware_id != "nvidia_h200"):
                raise ValueError("the captured TP transfer requires H200 collective hardware")
            if kind is KernelType.COMMUNICATION:
                if self.transfer.tier is not None:
                    raise ValueError("COMMUNICATION does not accept tier")
                if not self.transfer.topology:
                    raise ValueError("COMMUNICATION requires topology")
                if not self.transfer.operation:
                    raise ValueError("COMMUNICATION requires operation")
                if not self.transfer.bytes_semantics:
                    raise ValueError("COMMUNICATION requires bytes_semantics")
                if not self.transfer.backend:
                    raise ValueError("COMMUNICATION requires backend")
                if not self.transfer.resource_id:
                    raise ValueError("COMMUNICATION requires resource_id")
                if self.transfer.bytes <= 0:
                    raise ValueError("COMMUNICATION bytes must be positive")
                if len(self.transfer.participants) < 2:
                    raise ValueError(
                        "COMMUNICATION requires at least two participants")
                operation = self.transfer.operation
                collective_operations = {
                    "all_reduce", "all_gather", "all_to_all", "all_gatherv", "reduce_scatterv"}
                if operation in collective_operations:
                    if self.transfer.direction != "collective":
                        raise ValueError(
                            f"{operation} COMMUNICATION requires collective "
                            "direction")
                    expected_semantics = ("aggregate_input" if operation == "all_gatherv"
                        or self.transfer.traffic_matrix_bytes else "per_rank_input")
                    if self.transfer.bytes_semantics != expected_semantics:
                        raise ValueError(
                            f"{operation} COMMUNICATION requires "
                            f"{expected_semantics} bytes_semantics")
                    if (self.transfer.source_rank is not None
                            or self.transfer.destination_rank is not None):
                        raise ValueError(
                            f"{operation} COMMUNICATION does not accept "
                            "source/destination ranks")
                elif operation == "send_recv":
                    if self.transfer.direction != "point_to_point":
                        raise ValueError(
                            "send_recv COMMUNICATION requires point_to_point "
                            "direction")
                    if self.transfer.bytes_semantics != "payload":
                        raise ValueError(
                            "send_recv COMMUNICATION requires payload "
                            "bytes_semantics")
                    if len(self.transfer.participants) != 2:
                        raise ValueError(
                            "send_recv COMMUNICATION requires two participants")
                    source_rank = self.transfer.source_rank
                    destination_rank = self.transfer.destination_rank
                    if source_rank is None or destination_rank is None:
                        raise ValueError(
                            "send_recv COMMUNICATION requires source and "
                            "destination ranks")
                    if source_rank == destination_rank:
                        raise ValueError(
                            "send_recv COMMUNICATION endpoints must differ")
                    if {source_rank, destination_rank} != set(
                            self.transfer.participants):
                        raise ValueError(
                            "send_recv COMMUNICATION endpoints must exactly "
                            "match participants")
                else:
                    raise ValueError(
                        f"unknown COMMUNICATION operation: {operation!r}")
                if operation in ("all_reduce", "all_gather"):
                    if operation == "all_reduce":
                        collective_layouts = {
                            "fc2": "fully_connected",
                            "fullmesh": "fully_connected",
                            "mesh": "fully_connected",
                            "ring": "ring",
                            "tree": "tree",
                        }
                    elif operation == "all_gather":
                        collective_layouts = {
                            "fc2": "fully_connected",
                            "fullmesh": "fully_connected",
                            "mesh": "fully_connected",
                            "ring": "ring",
                        }
                    else:
                        raise AssertionError(
                            "validated collective operation disappeared")
                    if self.transfer.algorithm not in collective_layouts:
                        raise ValueError(
                            f"{operation} COMMUNICATION currently requires "
                            "the ring, tree, fc2, mesh, or fullmesh algorithm")
                    expected_topology = collective_layouts[
                        self.transfer.algorithm]
                    if self.transfer.topology != expected_topology:
                        raise ValueError(
                            f"{operation} {self.transfer.algorithm} "
                            f"COMMUNICATION requires {expected_topology} "
                            "topology")
                    if self.transfer.algorithm == "ring":
                        if (len(self.transfer.ring_order)
                                != len(self.transfer.participants)
                                or set(self.transfer.ring_order)
                                != set(self.transfer.participants)):
                            raise ValueError(
                                f"{operation} COMMUNICATION ring_order must "
                                "be a permutation of participants")
                    elif self.transfer.algorithm in (
                            "fc2", "mesh", "fullmesh", "tree"):
                        if self.transfer.ring_order:
                            raise ValueError(
                                f"{operation} {self.transfer.algorithm} "
                                "COMMUNICATION does not accept ring_order")
                    else:
                        raise AssertionError(
                            "validated collective algorithm disappeared")
                elif operation in ("all_to_all", "all_gatherv", "reduce_scatterv"):
                    if self.transfer.algorithm != "pairwise":
                        raise ValueError(
                            "all_to_all COMMUNICATION currently requires the "
                            "pairwise algorithm")
                    if self.transfer.topology != "fully_connected":
                        raise ValueError(
                            "all_to_all COMMUNICATION currently requires a "
                            "fully_connected topology")
                    if self.transfer.ring_order:
                        raise ValueError(
                            "all_to_all COMMUNICATION does not accept ring_order")
                    if operation == "all_to_all" and not self.transfer.traffic_matrix_bytes and self.transfer.bytes % len(
                            self.transfer.participants):
                        raise ValueError(
                            "all_to_all per-rank input bytes must divide the "
                            "participant count")
                elif operation == "send_recv":
                    if self.transfer.algorithm != "send_recv":
                        raise ValueError(
                            "send_recv COMMUNICATION requires send_recv "
                            "algorithm")
                    if self.transfer.topology != "point_to_point":
                        raise ValueError(
                            "send_recv COMMUNICATION requires point_to_point "
                            "topology")
                    if self.transfer.ring_order:
                        raise ValueError(
                            "send_recv COMMUNICATION does not accept ring_order")
                else:
                    raise ValueError(
                        f"unhandled COMMUNICATION operation: {operation!r}")
                if operation in ("all_reduce", "reduce_scatterv"):
                    if self.transfer.reduction != "sum":
                        raise ValueError(
                            "all_reduce COMMUNICATION currently requires sum "
                            "reduction")
                elif self.transfer.reduction is not None:
                    raise ValueError(
                        f"{operation} COMMUNICATION does not accept reduction")
                if self.transfer.backend not in (
                        "communication_roofline", "protobridge_surrogate"):
                    raise ValueError(
                        "COMMUNICATION backend must be "
                        "roofline or protobridge")
                if self.transfer.backend == "communication_roofline":
                    scale_up = (self.transfer.link in SCALE_UP_LINKS
                        and configured_aggregate_design(self.hardware_id) == "gpu"
                        and self.transfer.link == HWSpec.intra_node_rank_link(self.hardware_id))
                    if (not scale_up and self.transfer.link not in ("nvlink", "metaxlink", "hccs", "infiniband", "roce")
                            and not (self.transfer.link == "pcie" and self.transfer.traffic_matrix_bytes)
                            and not (self.transfer.link == "fpga-intra-card" and self.transfer.traffic_matrix_bytes)):
                        raise ValueError(
                            "analytical Roofline COMMUNICATION models only "
                            "declared scale-up fabrics, NVLink, MetaXLink, HCCS, InfiniBand, RoCE or "
                            "FPGA intra-card paths")
                    if ((self.transfer.link == "metaxlink" and self.hardware_id != "metax_c500")
                            or (self.transfer.link == "nvlink" and self.hardware_id == "metax_c500")):
                        raise ValueError("analytical MetaXLink requires its C500 hardware identity")
                    if ((self.transfer.link == "hccs" and self.hardware_id != "ascend_910b")
                            or (self.hardware_id == "ascend_910b" and self.transfer.link in ("nvlink", "metaxlink"))):
                        raise ValueError("analytical HCCS requires its Ascend910B hardware identity")
                    if (operation in ("all_reduce", "all_gather")
                            and self.transfer.algorithm != "ring"
                            and self.transfer.implementation not in (
                                VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM, VLLM_TORCH_SYMM_MEM_ALLREDUCE)):
                        raise ValueError(
                            "analytical Roofline all_reduce/all_gather "
                            "requires the ring algorithm")
                    if self.transfer.backend_config_sha256 is not None:
                        raise ValueError(
                            "analytical Roofline COMMUNICATION does not accept "
                            "backend_config_sha256")
                elif self.transfer.backend == "protobridge_surrogate":
                    if self.transfer.link not in (
                            "nvlink", "metaxlink", "hccs", "infiniband"):
                        raise ValueError(
                            "ProtoBridge COMMUNICATION link must be nvlink, "
                            "metaxlink, hccs, or infiniband")
                    if self.transfer.backend_config_sha256 is None:
                        raise ValueError(
                            "ProtoBridge COMMUNICATION requires a versioned "
                            "backend config SHA256")
                else:
                    raise ValueError(
                        f"unhandled COMMUNICATION backend: "
                        f"{self.transfer.backend!r}")
            elif kind is KernelType.MEMCPY:
                if (self.transfer.topology is not None
                        or self.transfer.tier is not None
                        or self.transfer.participants
                        or self.transfer.operation is not None and self.transfer.algorithm != "stream_memset"
                        or self.transfer.bytes_semantics is not None
                        or self.transfer.source_rank is not None
                        or self.transfer.destination_rank is not None
                        or self.transfer.ring_order
                        or self.transfer.reduction is not None
                        or self.transfer.backend is not None
                        or self.transfer.resource_id is not None
                        or self.transfer.backend_config_sha256 is not None):
                    raise ValueError(
                        "MEMCPY does not accept communication-specific fields")
                if self.transfer.algorithm == "aclrt_sdma_d2d":
                    if (self.hardware_id != "ascend_910b" or self.transfer.direction != "d2d"
                            or self.transfer.link != "dram"):
                        raise ValueError("ACL SDMA copy requires local 910B device-to-device DRAM operands")
                    return
                if self.transfer.algorithm == "stream_memset":
                    if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.transfer.direction != "d2d"
                            or self.transfer.operation != "zero" or self.transfer.link != "dram"):
                        raise ValueError(f"stream memset requires the {_sm90_source_device(hardware_id)} device-local zero write")
                    return
                if self.transfer.algorithm == "d2d_dram_payload_bound":
                    # Each contiguous result or batched state slice is read
                    # and written once at the device's declared DRAM peak.
                    if (self.hardware_id not in SM90_SOURCE_HARDWARE_IDS or self.transfer.direction != "d2d"
                            or self.transfer.link != "dram"):
                        raise ValueError("the analytical D2D payload bound requires a local H200/H20 DRAM copy")
                    return
                if self.transfer.algorithm == "fpga_engram_hbm_read":
                    if (configured_aggregate_design(self.hardware_id) != "fpga"
                            or self.transfer.direction != "hbm_read" or self.transfer.link != "dram"
                            or self.transfer.bytes <= 0 or self.transfer.bytes % 264):
                        raise ValueError("FPGA Engram requires a positive whole-record HBM payload")
                    return
                if self.transfer.algorithm == "fpga_staging":
                    if (configured_aggregate_design(self.hardware_id) != "fpga" or self.transfer.link != "ddr"
                            or self.transfer.direction not in (
                                "network_to_ddr", "ddr_to_buffer", "hbm_to_ddr", "ddr_to_network")):
                        raise ValueError("FPGA staging requires its DDR link, Intel design and explicit memory direction")
                    return
                if self.transfer.algorithm not in (
                        "dma", "native_d2d_flash_attention_copy", "maca_contiguous_bf16_graph_copy",
                        "stream_copy", "stream_copy_pinned",
                        "stream_copy_pageable", "stream_copy_bulk_d2d"):
                    raise ValueError(
                        "MEMCPY requires DMA, a source-bound C500 BF16 D2D copy, "
                        "or a supported stream copy")
                direction = self.transfer.direction
                if direction in ("d2d", "dtod", "device_to_device"):
                    if self.transfer.link != "dram":
                        raise ValueError("device MEMCPY requires the DRAM link")
                    if self.transfer.algorithm == "stream_copy_bulk_d2d" and self.hardware_id not in SM90_SOURCE_HARDWARE_IDS:
                        raise ValueError("bulk D2D uses the measured H200 stream-copy service on H200 and its declared proxy on H20")
                    if self.transfer.algorithm in (
                            "stream_copy_pinned", "stream_copy_pageable"):
                        raise ValueError(
                            "a device-to-device stream copy has no host "
                            "memory kind")
                    if (self.transfer.algorithm in (
                            "native_d2d_flash_attention_copy", "maca_contiguous_bf16_graph_copy")
                            and self.hardware_id != "metax_c500"):
                        raise ValueError(
                            "native BF16 D2D copy requires metax_c500")
                elif direction in (
                        "h2d", "d2h", "host_to_device", "device_to_host"):
                    if self.transfer.link != "pcie":
                        raise ValueError("host MEMCPY requires the PCIe link")
                    if self.transfer.algorithm == "stream_copy":
                        raise ValueError(
                            "a host stream copy must name pinned or pageable "
                            "host memory")
                    if self.transfer.algorithm not in (
                            "dma", "stream_copy_pinned",
                            "stream_copy_pageable"):
                        raise ValueError(
                            "native BF16 D2D copy requires a device-to-device transfer")
                else:
                    raise ValueError(
                        f"unknown MEMCPY direction: {self.transfer.direction!r}")
            elif kind is KernelType.KV_OFFLOAD:
                if (self.transfer.topology is not None
                        or self.transfer.participants
                        or self.transfer.operation is not None
                        or self.transfer.bytes_semantics is not None
                        or self.transfer.source_rank is not None
                        or self.transfer.destination_rank is not None
                        or self.transfer.ring_order
                        or self.transfer.reduction is not None
                        or self.transfer.backend is not None
                        or self.transfer.resource_id is not None
                        or self.transfer.backend_config_sha256 is not None):
                    raise ValueError(
                        "KV_OFFLOAD does not accept communication-specific "
                        "fields")
                if not self.transfer.tier:
                    raise ValueError("KV_OFFLOAD requires tier")
                if self.transfer.algorithm != "dma":
                    raise ValueError("KV_OFFLOAD currently models only DMA")
                if self.transfer.direction not in ("load", "evict"):
                    raise ValueError(
                        "KV_OFFLOAD direction must be 'load' or 'evict'")
                if self.transfer.link not in ("pcie", "nvlink", "nvlink_c2c"):
                    raise ValueError("KV_OFFLOAD link must be 'pcie', 'nvlink' or 'nvlink_c2c'")
                if self.transfer.link == "nvlink_c2c" and (self.transfer.tier != "host"
                        or not HWSpec.source_contract_supported("declared_grace_c2c", self.hardware_id)):
                    raise ValueError("C2C KV transfer requires a Grace host tier")
            else:
                raise AssertionError(
                    f"unhandled validated transfer kind: {kind.value}")
        else:
            raise ValueError(f"unhandled kernel kind: {kind.value}")


_CURRENT_VECTOR_SPECS = ContextVar("current_vector_specs", default=None)
_VECTOR_CONSTRUCTOR = KernelSpec, KernelSpec.__init__, KernelSpec.__post_init__


def _selected_vector_spec(hardware_id, shape, dtype, variant, launch, attributes, **support):
    """Share a validated vector declaration only after current launch selection."""
    scope = _CURRENT_VECTOR_SPECS.get()
    key = None
    if (scope is not None and "tokens_per_expert" not in attributes
            and KernelSpec is _VECTOR_CONSTRUCTOR[0] and KernelSpec.__init__ is _VECTOR_CONSTRUCTOR[1]
            and KernelSpec.__post_init__ is _VECTOR_CONSTRUCTOR[2]):
        from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import _config_matcher, _kernel_records, _serialize_source
        cache, limit = scope
        # Request lengths and routing can change without affecting a helper.
        # Match its full input after selection, including graph token counts,
        # then recheck every mutable edge of the retained declaration.
        inputs = hardware_id, shape, dtype, variant, launch, attributes, support
        if _kernel_records(inputs) is not None:
            key = _serialize_source(inputs)
            if key in cache:
                spec, proof = cache[key]
                if _config_matcher()(proof):
                    cache.move_to_end(key)
                    return spec
    spec = KernelSpec(KernelType.VECTOR, hardware_id, shape, dtype=dtype, variant=variant,
        launch=launch, attributes=attributes, **support)
    if key is not None:
        proof = _kernel_records(spec)
        if proof is not None:
            cache[key] = spec, proof
            cache.move_to_end(key)
            if len(cache) > limit:
                cache.popitem(last=False)
    return spec


def _check_prediction_time(field: str, value: float) -> None:
    if ((type(value) is float or
         (not isinstance(value, bool) and isinstance(value, (int, float))))
            and math.isfinite(value) and value >= 0):
        return
    raise ValueError(
        f"prediction times must be finite and non-negative: {field}={value!r}")


def _prediction_breakdown(field: str, values: Mapping[str, float]) -> Mapping[str, float]:
    if type(values) is not dict and not isinstance(values, Mapping):
        raise TypeError(f"{field} must be a mapping")
    # Validate the private snapshot in a single pass. In particular, a custom
    # mapping cannot supply different values when copied after validation.
    owned = values.copy() if type(values) is dict else dict(values)
    check = _prediction_cache._normalized_prediction_fields
    if check is not None and check(owned):
        return MappingProxyType(owned)
    for name, value in owned.items():
        if not isinstance(name, str) or not name:
            raise TypeError(
                f"prediction breakdown keys must be non-empty strings: {name!r}")
        if type(value) is float and value >= 0 and math.isfinite(value):
            continue
        _check_prediction_time(f"{field}[{name!r}]", value)
    return MappingProxyType(owned)


@dataclass(frozen=True)
class KernelCost:
    """Predicted latency and physical breakdown for one complete KernelSpec."""

    t_total_s: float
    t_per_group: Mapping[str, float]
    t_launch_s: float
    bottleneck_group: str
    t_per_resource: Mapping[str, float]
    diagnostics: Optional[PredictionDiagnostics] = None

    # An additional source-proved bound for the actual dispatch when available.
    # The mathematical Roofline in t_total_s remains the operator aggregation input.
    dispatched_roofline_s: Optional[float] = None

    def __post_init__(self) -> None:
        _check_prediction_time("t_total_s", self.t_total_s)
        _check_prediction_time("t_launch_s", self.t_launch_s)
        if self.dispatched_roofline_s is not None:
            _check_prediction_time("dispatched_roofline_s", self.dispatched_roofline_s)
        if not isinstance(self.bottleneck_group, str) or not self.bottleneck_group:
            raise ValueError("prediction bottleneck_group must be non-empty")
        if (self.diagnostics is not None
                and not isinstance(self.diagnostics, PredictionDiagnostics)):
            raise TypeError(
                "prediction diagnostics must be PredictionDiagnostics or None")
        object.__setattr__(self, "t_per_group", _prediction_breakdown("t_per_group", self.t_per_group))
        object.__setattr__(self, "t_per_resource", _prediction_breakdown("t_per_resource", self.t_per_resource))

    @property
    def t_total_ns(self) -> float:
        return self.t_total_s * 1e9


# FULL captures every call of the step, so any spec carrying it is a graph
# node.  PIECEWISE does not: the runtime leaves the configured split-op kinds
# eager and captures only the runs between them, and which side of that
# boundary a call falls on is a property of the step's call sequence, not of
# the KernelSpec.  A KernelSpec cannot answer it, so PIECEWISE stays on the
# standalone floor rather than charging a replayed node's span to calls the
# runtime launches one at a time.
_GRAPH_REPLAYED_RUNTIME_MODES = ("FULL",)


def glm_tp8_full_kernel(kernel, model_input_tokens):
    """Bind the unpadded FULL decoder bucket to its existing physical launch."""
    if type(model_input_tokens) is not int or model_input_tokens not in (1, 2):
        raise ValueError("GLM TP8 FULL requires one or two physical token rows")
    if kernel.hardware_id != "nvidia_h200":
        raise ValueError("GLM TP8 FULL requires H200")
    if kernel.transfer is not None:
        if kernel.transfer.bytes != model_input_tokens * VLLM_GLM_ALLREDUCE_BF16_ROW_BYTES:
            raise ValueError("GLM TP8 collective payload must match the FULL decoder rows")
        return replace(kernel, transfer=replace(kernel.transfer, cuda_graph_replayed=True))
    aliases = {"dtype_bytes", "elements"}
    if kernel.kind is KernelType.VECTOR and kernel.variant in ("rmsnorm", "add_rmsnorm"):
        aliases.add("tok")
    physical = {name: extent for name, extent in kernel.shape.items() if name not in aliases}
    return replace(kernel, attributes={**kernel.attributes, "graph_runtime_mode": "FULL",
        "graph_logical_tokens": model_input_tokens, "graph_model_input_tokens": model_input_tokens,
        "model_input_shape": physical})


def graph_replayed_launch(kernel) -> bool:
    """Whether this spec executes as a node of a replayed CUDA graph.

    Execution owners may supply an explicit paired graph capture or a graph
    runtime mode. Both execute kernel nodes inside a graph replay.
    """

    if isinstance(kernel, KernelSpec) and (kernel.paired_graph_lower_nodes is not None
            or (kernel.transfer is not None and kernel.transfer.cuda_graph_replayed)):
        return True
    attributes = kernel.attributes
    if "graph_runtime_mode" not in attributes:
        return False
    return attributes["graph_runtime_mode"] in _GRAPH_REPLAYED_RUNTIME_MODES



def prediction_from_ns(latency_ns: float, group: str,
                       launch_ns: float = 0.0) -> KernelCost:
    seconds = float(latency_ns) / 1e9
    return KernelCost(
        t_total_s=seconds,
        t_per_group={group: seconds},
        t_launch_s=float(launch_ns) / 1e9,
        bottleneck_group=group,
        t_per_resource={group: seconds},
    )
