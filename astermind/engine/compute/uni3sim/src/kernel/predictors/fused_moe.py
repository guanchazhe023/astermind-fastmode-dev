"""Complete-spec fused-MoE grouped-projection prediction."""

from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import (
    RuntimeCache, _config_matcher, _current_plan_storage, _kernel_records, runtime_lru_cache,
)

import dataclasses
import math
from dataclasses import dataclass
from functools import lru_cache
from types import FunctionType, MethodType
from typing import Optional, Tuple

from astermind.engine.compute.uni3sim.src.kernel.formula import PerformanceFormula
from astermind.engine.compute.uni3sim.src.kernel.kernel_base import KernelPredictor
from astermind.engine.compute.uni3sim.src.kernel.hardware_ids import SM90_SOURCE_HARDWARE_IDS
from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import (
    BF16_EXPERT_MATH_CONTRACTS,
    KernelType,
    KernelSpec,
    REFINED_FP8_MOE_QUANT,
    linear_expert_partition,
)
from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import clamped_silu_source_arithmetic, silu_source_arithmetic, VectorPredictor
from astermind.engine.compute.uni3sim.src.kernel.predictors.gemm_block_fp8 import _block_fp8_matmul_payloads
from astermind.engine.compute.uni3sim.src.kernel.predictors.gemm import _unquantized_matmul_math
from astermind.engine.compute.uni3sim.src.kernel.cache_traffic_sim import (
    simulate_cann_grouped_moe_operands,
    simulate_moe_tile_program,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_marlin import kimi_marlin_launch_contract
from astermind.engine.compute.uni3sim.src.kernel.launch_config.fused_moe_tiling import (
    CANN_GROUPED_MATMUL_K_PROGRAM_PARAMETER_NAMES,
    CANN_GROUPED_MATMUL_ROW_MAJOR_MAX_M_BLOCKS,
    validate_cann_grouped_matmul_k,
    cann_grouped_matmul_k_program,
    fused_moe_output_relayout_sources,
    observed_fused_moe_output_relayout_bytes,
    observed_fused_moe_output_conversion_warp_instructions,
    source_fused_moe_output_conversion_warp_instructions,
    observed_fused_moe_startup_entry_issue,
    observed_fused_moe_operand_shared_work,
    observed_fused_moe_matrix_preparation_issue,
    sm90_fp8_tile_program,
)
from astermind.engine.compute.uni3sim.src.kernel.model_contract import (
    AnalyticalPhase,
    PredictionDiagnostics,
    AnalyticalPhaseLedger,
    CannGroupedMatmulEnvelopeDemand,
    ComputeDemand,
    ComputeExactRequestDemand,
    GpuGroupedGemmPipelineEnvelopeDemand,
    MemoryAccessClassDemand,
    MemoryAccessClassService,
    MemoryAccessClassSignature,
    MemoryNodeDemand,
    MemoryPathDemand,
    MemorySourceDemand,
    METAX_GROUPED_OPERAND_PIPELINE_MECHANISM_KEYS,
    MetaxGroupedOperandPipelineDemand,
    PhaseComputeDemand,
    PhaseMemoryDemand,
    PipelineStageDemand,
    PipelineTaskProgramDemand,
    PipelineWorkPlan,
    MACA_BF16_W1_ROUTER_PROGRAM,
    SOURCE_FUSED_MOE_W2_ROUTED_WEIGHT_PROGRAM_PARAMETER,
)
from astermind.engine.compute.uni3sim.src.kernel.predictors.common import (
    _two_step_work,
    _with_graph_regime,
    PredictionInput,
    attach_structured_contract,
    initial_device_demands,
    build_aggregate_gpu_input,
    bind_memory_access_class_template,
    build_forward_demand,
    gpu_cache_scope_dram_bytes,
    gpu_cache_scope_roofline,
    gpu_memory_source,
    gpu_partial_limitations,
    launch_wave_geometry,
    npu_launch_floor_contract,
    prediction_from_ns,
    roofline_ns,
    sum_serial_kernel_costs,
    validated_l2_miss_rate,
    merge_operand_read_paths,
    attach_matmul_issue_work,
    attach_recurrent_matmul_pipeline,
    attach_single_panel_matmul_pipeline,
    attach_async_copy_ring_capacity,
    coalesced_copy_fanouts,
    coalesced_copy_name,
    copy_ring_covers,
    copy_ring_name,
    finite_copy_name,
    single_panel_copy_name,
    attach_finite_async_copy_progress_floor,
    attach_coalesced_async_copy_progress_floor,
    attach_recurrent_matmul_scalar_epilogue,
    attach_single_panel_prefetched_scalar_epilogue,
)


_GROUPED_OPERAND_SERVICE = "grouped_fused_moe_operand_read"
_GROUPED_OPERAND_PIPELINE_SERVICE = (
    "grouped_fused_moe_operand_pipeline")
_GROUPED_WEIGHT_OVERLAPPED_DRAM_MISS_SERVICE = (
    "grouped_fused_moe_weight_overlapped_dram_miss_pipeline")
_NVIDIA_BM64_GSM8_FIVE_THREE_W1_SERVICE = (
    "nvidia_bm64_gsm8_5_3_w1_operand_pipeline")
_NVIDIA_EIGHT_EXPERT_68_ACTIVE_72_MAX_W1_SERVICE = (
    "nvidia_eight_expert_68_active_72_max_fused_moe_w1_operand_pipeline")
_NVIDIA_EIGHT_EXPERT_132_ACTIVE_136_MAX_W1_SERVICE = (
    "nvidia_eight_expert_132_active_136_max_fused_moe_w1_operand_pipeline")
_NVIDIA_E512_DEEP_W2_SERVICE = (
    "nvidia_e512_deep_fused_moe_w2_operand_pipeline")
_NVIDIA_E128_DEEP_W2_SERVICE = (
    "nvidia_e128_deep_fused_moe_w2_operand_pipeline")
_NVIDIA_E128_H4096_4156_ACTIVE_4222_MAX_W1_SERVICE = (
    "nvidia_e128_h4096_4156_active_4222_max_"
    "fused_moe_w1_operand_pipeline")
_NVIDIA_E128_H4096_4156_ACTIVE_4222_MAX_W1_M_TILE_CENSUS = (
    33, 32, 32, 32, 32, 32, 32, 31, 33, 31, 32, 32, 33, 31, 32, 33,
    31, 32, 32, 31, 33, 32, 33, 31, 33, 33, 33, 33, 31, 32, 31, 33,
    33, 33, 32, 33, 32, 33, 32, 32, 31, 33, 33, 33, 33, 32, 32, 32,
    32, 33, 33, 32, 32, 33, 33, 31, 32, 33, 32, 33, 33, 34, 32, 33,
    34, 34, 33, 33, 32, 32, 33, 32, 32, 34, 33, 33, 33, 32, 32, 33,
    32, 33, 34, 32, 33, 34, 32, 33, 34, 33, 33, 32, 32, 33, 32, 31,
    32, 33, 32, 33, 32, 32, 33, 33, 31, 32, 33, 33, 34, 32, 33, 32,
    31, 33, 33, 33, 32, 33, 33, 33, 33, 32, 33, 32, 34, 32, 32, 32)
_NVIDIA_E128_H2048_8250_ACTIVE_8318_MAX_SERVICE_BY_VARIANT = {
    "w1": (
        "nvidia_e128_h2048_8250_active_8318_max_"
        "fused_moe_w1_operand_pipeline"),
    "w2": (
        "nvidia_e128_h2048_8250_active_8318_max_"
        "fused_moe_w2_operand_pipeline"),
}
_NVIDIA_E128_H2048_8250_ACTIVE_8318_MAX_M_TILE_CENSUS = (
    64, 66, 65, 64, 63, 65, 66, 64, 64, 65, 64, 65, 63, 66, 64, 65,
    64, 64, 64, 63, 66, 66, 65, 65, 66, 62, 64, 64, 65, 65, 64, 63,
    64, 65, 65, 64, 66, 64, 64, 64, 65, 65, 63, 65, 65, 66, 63, 64,
    65, 64, 64, 65, 64, 64, 64, 64, 65, 64, 65, 66, 65, 65, 65, 65,
    63, 65, 66, 64, 66, 64, 64, 64, 64, 65, 63, 64, 66, 64, 63, 65,
    63, 64, 64, 64, 65, 66, 65, 64, 65, 65, 66, 64, 65, 65, 64, 66,
    63, 66, 66, 65, 63, 65, 63, 63, 64, 64, 63, 65, 63, 65, 64, 65,
    64, 64, 64, 64, 64, 63, 64, 64, 64, 65, 64, 65, 65, 64, 65, 66,
)
_NVIDIA_E8_H6144_DEEP_W2_SERVICE = (
    "nvidia_e8_h6144_deep_fused_moe_w2_operand_pipeline")
_NVIDIA_E8_H6144_260_ACTIVE_264_MAX_W2_SERVICE = (
    "nvidia_e8_h6144_260_active_264_max_fused_moe_w2_operand_pipeline")
_NVIDIA_E8_H6144_DEEP_W1_SERVICE = (
    "nvidia_e8_h6144_deep_fused_moe_w1_operand_pipeline")
_NVIDIA_E8_H6144_DEEP_W1_M_TILE_CENSUS = (
    128, 129, 127, 128, 127, 130, 129, 130)
_NVIDIA_E8_H6144_8_ACTIVE_9_MAX_W1_SERVICE = (
    "nvidia_e8_h6144_8_active_9_max_fused_moe_w1_operand_pipeline")
_NVIDIA_E8_H6144_8_ACTIVE_9_MAX_W2_SERVICE = (
    "nvidia_e8_h6144_8_active_9_max_fused_moe_w2_operand_pipeline")
_NVIDIA_E8_H4096_515_ACTIVE_520_MAX_W2_SERVICE = (
    "nvidia_e8_h4096_515_active_520_max_fused_moe_w2_operand_pipeline")
_NVIDIA_E8_H4096_1027_ACTIVE_1032_MAX_W2_SERVICE = (
    "nvidia_e8_h4096_1027_active_1032_max_fused_moe_w2_operand_pipeline")
_NVIDIA_E8_H4096_EXACT_W2_SERVICE_BY_TOPOLOGY = {
    (515, 520): _NVIDIA_E8_H4096_515_ACTIVE_520_MAX_W2_SERVICE,
    (1027, 1032): _NVIDIA_E8_H4096_1027_ACTIVE_1032_MAX_W2_SERVICE,
}
_NVIDIA_E8_H4096_EXACT_W2_M_TILE_CENSUS_BY_TOPOLOGY = {
    (515, 520): (64, 65, 65, 64, 65, 65, 63, 64),
    (1027, 1032): (127, 131, 130, 127, 127, 128, 129, 128),
}
_NVIDIA_E512_H4096_DEEP_W1_SERVICE = (
    "nvidia_e512_h4096_deep_fused_moe_w1_operand_pipeline")
_NVIDIA_E512_H4096_DEEP_W1_M_TILE_CENSUS = (
    11, 10, 11, 10, 10, 10, 10, 10, 10, 11, 10, 10, 10, 11, 10, 11,
    10, 10, 10, 10, 11, 11, 11, 10, 11, 11, 10, 11, 10, 11, 10, 10,
    11, 11, 10, 10, 10, 10, 11, 11, 10, 11, 11, 11, 10, 11, 10, 10,
    11, 12, 10, 11, 10, 10, 11, 10, 10, 11, 11, 11, 11, 11, 11, 10,
    11, 11, 11, 11, 11, 10, 11, 10, 10, 11, 11, 11, 10, 10, 11, 11,
    11, 11, 11, 10, 10, 11, 10, 11, 11, 11, 10, 11, 10, 11, 10, 10,
    11, 10, 10, 11, 10, 11, 11, 11, 11, 11, 11, 10, 11, 10, 11, 10,
    10, 11, 11, 11, 11, 10, 11, 11, 10, 10, 11, 10, 11, 10, 10, 11,
    11, 10, 11, 10, 10, 10, 10, 11, 11, 10, 10, 11, 11, 10, 11, 10,
    11, 11, 11, 11, 10, 10, 11, 10, 11, 11, 11, 10, 10, 10, 10, 11,
    11, 11, 11, 11, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 11, 11, 11, 10, 11, 10, 11, 11, 10, 11, 11, 11, 10, 11,
    11, 11, 11, 11, 10, 10, 10, 11, 10, 11, 10, 10, 10, 11, 10, 11,
    10, 10, 11, 11, 10, 11, 11, 11, 11, 11, 10, 10, 10, 11, 11, 10,
    10, 10, 10, 11, 10, 10, 10, 10, 10, 11, 10, 10, 11, 10, 10, 11,
    10, 11, 11, 10, 10, 11, 10, 10, 11, 11, 11, 11, 10, 10, 11, 10,
    10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 10, 10, 11, 10, 10, 10,
    10, 11, 10, 10, 10, 10, 10, 10, 11, 10, 11, 11, 10, 9, 10, 11,
    11, 10, 11, 10, 11, 10, 10, 10, 10, 11, 11, 11, 11, 10, 10, 10,
    10, 11, 11, 10, 10, 10, 11, 10, 10, 10, 10, 11, 10, 11, 10, 11,
    11, 11, 11, 10, 10, 11, 11, 10, 11, 10, 11, 11, 11, 10, 10, 10,
    10, 11, 10, 11, 11, 10, 9, 10, 10, 11, 11, 10, 10, 10, 11, 10,
    11, 10, 11, 11, 11, 10, 11, 10, 10, 10, 11, 11, 11, 11, 10, 10,
    10, 11, 11, 11, 11, 11, 11, 10, 11, 10, 11, 11, 11, 11, 10, 11,
    11, 11, 10, 10, 10, 10, 10, 10, 11, 10, 11, 10, 11, 10, 11, 11,
    10, 11, 10, 10, 11, 11, 11, 10, 11, 11, 11, 11, 11, 10, 10, 11,
    11, 11, 10, 11, 10, 12, 10, 10, 11, 10, 10, 11, 10, 11, 10, 11,
    10, 10, 11, 10, 10, 10, 10, 11, 10, 10, 10, 10, 10, 11, 11, 10,
    11, 10, 10, 10, 11, 10, 11, 10, 10, 11, 10, 11, 10, 10, 11, 11,
    10, 10, 11, 10, 11, 11, 10, 11, 11, 10, 11, 11, 11, 10, 11, 10,
    11, 11, 10, 10, 10, 10, 11, 11, 10, 11, 11, 10, 11, 10, 11, 10,
    10, 11, 10, 10, 10, 10, 11, 10, 11, 11, 10, 10, 11, 9, 10, 11)
_NVIDIA_E256_H7168_DEEP_W1_SERVICE = (
    "nvidia_e256_h7168_deep_fused_moe_w1_operand_pipeline")
_NVIDIA_E256_H7168_DEEP_W2_SERVICE = (
    "nvidia_e256_h7168_deep_fused_moe_w2_operand_pipeline")
_NVIDIA_E256_H7168_MID_WORKSPACE_W1_SERVICE = (
    "nvidia_e256_h7168_mid_workspace_fused_moe_w1_operand_pipeline")
_NVIDIA_E256_H7168_MID_WORKSPACE_W2_SERVICE = (
    "nvidia_e256_h7168_mid_workspace_fused_moe_w2_operand_pipeline")
_NVIDIA_E256_H7168_2166_EXACT_W1_SERVICE = (
    "nvidia_e256_h7168_2166_exact_w1_operand_pipeline")
_NVIDIA_E256_H7168_2166_W1_M_TILE_CENSUS = (
    8, 9, 8, 8, 9, 8, 8, 9, 8, 9, 8, 8, 9, 9, 9, 8,
    8, 9, 8, 8, 8, 9, 8, 8, 8, 9, 9, 9, 9, 9, 8, 8,
    10, 8, 8, 8, 9, 8, 8, 8, 9, 8, 9, 8, 8, 9, 8, 8,
    8, 8, 8, 8, 9, 9, 9, 9, 9, 8, 8, 8, 9, 9, 9, 8,
    8, 9, 9, 8, 8, 9, 8, 8, 8, 8, 8, 9, 8, 9, 8, 8,
    9, 9, 8, 8, 8, 8, 8, 9, 8, 9, 8, 8, 9, 8, 8, 9,
    10, 8, 8, 8, 9, 9, 9, 8, 9, 9, 9, 8, 9, 8, 8, 8,
    8, 8, 9, 9, 8, 8, 8, 8, 9, 8, 9, 9, 8, 9, 8, 8,
    8, 8, 8, 9, 9, 8, 9, 9, 8, 9, 8, 8, 8, 8, 8, 8,
    8, 9, 9, 9, 8, 10, 8, 8, 8, 9, 8, 9, 8, 8, 8, 8,
    9, 9, 9, 8, 9, 8, 9, 9, 9, 8, 9, 8, 9, 9, 8, 8,
    8, 8, 9, 9, 8, 8, 9, 8, 9, 8, 9, 9, 8, 9, 8, 9,
    8, 9, 8, 9, 8, 9, 9, 9, 9, 8, 8, 8, 9, 8, 8, 9,
    8, 9, 9, 8, 8, 9, 8, 8, 9, 9, 9, 9, 9, 9, 8, 9,
    8, 8, 9, 8, 8, 8, 9, 9, 9, 9, 8, 8, 8, 8, 9, 9,
    8, 9, 9, 8, 9, 9, 8, 9, 8, 9, 9, 8, 8, 8, 9, 9)
_NVIDIA_E256_H7168_DEEP_M_TILE_CENSUS = (
    17, 17, 16, 16, 16, 16, 17, 17, 17, 16, 17, 16, 16, 17, 17, 17,
    16, 16, 16, 17, 17, 16, 16, 16, 16, 16, 17, 16, 16, 16, 17, 17,
    16, 16, 17, 17, 17, 16, 16, 17, 16, 17, 16, 17, 16, 16, 16, 17,
    16, 17, 16, 16, 17, 17, 16, 16, 16, 17, 17, 16, 17, 17, 16, 17,
    16, 16, 16, 17, 16, 17, 16, 16, 17, 17, 17, 16, 17, 16, 16, 16,
    17, 17, 16, 16, 16, 17, 16, 16, 17, 17, 16, 16, 17, 17, 16, 17,
    17, 17, 16, 17, 16, 16, 17, 17, 16, 16, 16, 17, 17, 17, 17, 17,
    16, 17, 16, 16, 16, 17, 17, 17, 17, 16, 17, 15, 17, 16, 16, 16,
    17, 17, 17, 17, 17, 16, 17, 16, 16, 16, 17, 16, 16, 17, 17, 16,
    17, 16, 16, 17, 16, 17, 16, 16, 17, 17, 17, 16, 16, 16, 16, 16,
    16, 17, 16, 17, 17, 16, 17, 16, 17, 17, 17, 17, 17, 16, 16, 16,
    17, 17, 16, 16, 17, 16, 17, 17, 16, 16, 17, 16, 17, 17, 17, 17,
    17, 16, 16, 16, 16, 17, 16, 16, 17, 16, 16, 17, 16, 17, 17, 17,
    17, 17, 17, 17, 17, 16, 16, 16, 17, 17, 17, 17, 17, 18, 16, 17,
    16, 16, 18, 16, 17, 17, 16, 17, 17, 17, 17, 16, 17, 16, 17, 17,
    16, 17, 17, 16, 18, 16, 16, 17, 17, 16, 16, 17, 17, 16, 17, 17)
_NVIDIA_E256_H7168_2166_ACTIVE_2300_MAX_W2_SERVICE = (
    "nvidia_e256_h7168_2166_active_2300_max_fused_moe_w2_operand_pipeline")
_NVIDIA_DEEP_H2880_W1_W2_SERVICE = (
    "nvidia_deep_h2880_fused_moe_operand_pipeline")
_NVIDIA_E32_H2880_32_ACTIVE_36_MAX_W1_SERVICE = (
    "nvidia_e32_h2880_32_active_36_max_fused_moe_w1_operand_pipeline")
_NVIDIA_E32_H2880_32_ACTIVE_36_MAX_W2_SERVICE = (
    "nvidia_e32_h2880_32_active_36_max_fused_moe_w2_operand_pipeline")
_NVIDIA_E32_H2880_143_ACTIVE_160_MAX_W1_SERVICE = (
    "nvidia_e32_h2880_143_active_160_max_fused_moe_w1_operand_pipeline")
_NVIDIA_E32_H2880_143_ACTIVE_160_MAX_W2_SERVICE = (
    "nvidia_e32_h2880_143_active_160_max_fused_moe_w2_operand_pipeline")
_NVIDIA_E512_1001_ACTIVE_1144_MAX_W1_SERVICE = (
    "nvidia_e512_1001_active_1144_max_fused_moe_w1_operand_pipeline")
_NVIDIA_E512_1001_ACTIVE_1144_MAX_W2_SERVICE = (
    "nvidia_e512_1001_active_1144_max_fused_moe_w2_operand_pipeline")
_NVIDIA_BM64_E128_574_ACTIVE_638_MAX_W1_SERVICE = (
    "nvidia_bm64_e128_574_active_638_max_fused_moe_w1_operand_pipeline")
_NVIDIA_BM64_E128_574_ACTIVE_638_MAX_W2_SERVICE = (
    "nvidia_bm64_e128_574_active_638_max_fused_moe_w2_operand_pipeline")
_NVIDIA_E128_H2880_1084_ACTIVE_1150_EXACT_W1_SERVICE = (
    "nvidia_e128_h2880_1084_active_1150_exact_w1_operand_pipeline")
_NVIDIA_E128_H2880_1084_ACTIVE_1150_EXACT_W2_SERVICE = (
    "nvidia_e128_h2880_1084_active_1150_exact_w2_operand_pipeline")
_NVIDIA_E128_H2880_1084_ACTIVE_1150_M_TILE_CENSUS = (
    8, 8, 8, 8, 8, 9, 8, 8, 8, 9, 8, 9, 8, 8, 8, 9,
    9, 9, 8, 8, 9, 9, 8, 9, 8, 8, 9, 9, 8, 8, 9, 8,
    9, 9, 8, 8, 9, 8, 8, 8, 8, 8, 8, 9, 9, 8, 8, 9,
    9, 9, 8, 8, 9, 8, 8, 8, 8, 9, 8, 9, 9, 9, 8, 9,
    9, 8, 8, 8, 9, 9, 9, 8, 8, 9, 9, 9, 8, 9, 9, 9,
    9, 9, 8, 9, 8, 9, 8, 8, 9, 9, 8, 9, 8, 8, 9, 8,
    8, 9, 9, 8, 9, 8, 8, 8, 9, 9, 9, 8, 8, 8, 8, 8,
    9, 9, 9, 8, 9, 8, 9, 8, 8, 9, 9, 9, 9, 8, 9, 8)
_NVIDIA_BM16_H2880_31_ACTIVE_SERVICE = (
    "nvidia_bm16_h2880_31_active_fused_moe_operand_pipeline")
_NVIDIA_BM16_H2880_53_ACTIVE_SERVICE = (
    "nvidia_bm16_h2880_53_active_fused_moe_operand_pipeline")
_NVIDIA_BM16_E128_88_ACTIVE_128_MAX_W1_SERVICE = (
    "nvidia_bm16_e128_88_active_128_max_fused_moe_w1_operand_pipeline")
_NVIDIA_BM16_E128_88_ACTIVE_128_MAX_W2_SERVICE = (
    "nvidia_bm16_e128_88_active_128_max_fused_moe_w2_operand_pipeline")
_NVIDIA_BM16_E128_177_ACTIVE_248_MAX_W1_SERVICE = (
    "nvidia_bm16_e128_177_active_248_max_fused_moe_w1_operand_pipeline")
_NVIDIA_BM16_E128_177_ACTIVE_248_MAX_W2_SERVICE = (
    "nvidia_bm16_e128_177_active_248_max_fused_moe_w2_operand_pipeline")
_NVIDIA_BM16_E8_7_ACTIVE_8_MAX_W1_SERVICE = (
    "nvidia_bm16_e8_7_active_8_max_fused_moe_w1_operand_pipeline")
_NVIDIA_BM16_E8_7_ACTIVE_8_MAX_W2_SERVICE = (
    "nvidia_bm16_e8_7_active_8_max_fused_moe_w2_operand_pipeline")
_NVIDIA_BM16_E8_H6144_7_ACTIVE_8_MAX_W1_SERVICE = (
    "nvidia_bm16_e8_h6144_7_active_8_max_fused_moe_w1_operand_pipeline")
_NVIDIA_BM16_E8_H6144_7_ACTIVE_8_MAX_W2_SERVICE = (
    "nvidia_bm16_e8_h6144_7_active_8_max_fused_moe_w2_operand_pipeline")
_NVIDIA_BM16_E256_16_ACTIVE_241_MAX_W2_SERVICE = (
    "nvidia_bm16_e256_16_active_241_max_fused_moe_w2_operand_pipeline")
_NVIDIA_BM16_E512_20_ACTIVE_482_MAX_W2_SERVICE = (
    "nvidia_bm16_e512_20_active_482_max_fused_moe_w2_operand_pipeline")
_METAX_GROUPED_OPERAND_LONG_K_SERVICE = (
    "metax_grouped_fused_moe_long_k_operand_pipeline")
_METAX_GROUPED_OPERAND_WIDE_N_SERVICE = (
    "metax_grouped_fused_moe_wide_n_operand_pipeline")
_METAX_GLOBAL_DEEP_OPERAND_LONG_K_SERVICE = (
    "metax_global_deep_fused_moe_long_k_operand_pipeline")
_METAX_GLOBAL_LARGE_OPERAND_WIDE_N_SERVICE = (
    "metax_global_large_fused_moe_wide_n_operand_pipeline")
_METAX_LONG_LIFETIME_OPERAND_LONG_K_SERVICE = (
    "metax_long_lifetime_fused_moe_long_k_operand_pipeline")
_METAX_LONG_LIFETIME_OPERAND_WIDE_N_SERVICE = (
    "metax_long_lifetime_fused_moe_wide_n_operand_pipeline")
_METAX_REPEATED_OPERAND_DEEP_K_SERVICE = (
    "metax_repeated_fused_moe_deep_k_operand_pipeline")
_METAX_REPEATED_OPERAND_WIDE_N_SERVICE = (
    "metax_repeated_fused_moe_wide_n_operand_pipeline")
_METAX_REPEATED_OPERAND_BALANCED_N_SERVICE = (
    "metax_repeated_fused_moe_balanced_n_operand_pipeline")
_METAX_REPEATED_OPERAND_MID_LONG_K_SERVICE = (
    "metax_repeated_fused_moe_mid_long_k_operand_pipeline")
_METAX_REPEATED_OPERAND_MID_WIDE_N_SERVICE = (
    "metax_repeated_fused_moe_mid_wide_n_operand_pipeline")
_METAX_SINGLE_TILE_OPERAND_LONG_K_SERVICE = (
    "metax_single_tile_fused_moe_long_k_operand_pipeline")
_METAX_SINGLE_TILE_OPERAND_WIDE_N_SERVICE = (
    "metax_single_tile_fused_moe_wide_n_operand_pipeline")
_METAX_EIGHT_EXPERT_EIGHT_ACTIVE_TWELVE_MAX_W2_SERVICE = (
    "metax_eight_expert_eight_active_twelve_max_fused_moe_w2_operand_pipeline")
_METAX_EIGHT_EXPERT_SINGLE_TILE_LARGE_W1_SERVICE = (
    "metax_eight_expert_single_tile_large_fused_moe_w1_operand_pipeline")
_METAX_EIGHT_EXPERT_SINGLE_TILE_LARGE_W2_SERVICE = (
    "metax_eight_expert_single_tile_large_fused_moe_w2_operand_pipeline")
_METAX_EIGHT_EXPERT_SMALL_SINGLE_TILE_W1_SERVICE = (
    "metax_eight_expert_small_single_tile_fused_moe_w1_operand_pipeline")
_METAX_EIGHT_EXPERT_SMALL_SINGLE_TILE_W2_SERVICE = (
    "metax_eight_expert_small_single_tile_fused_moe_w2_operand_pipeline")
_METAX_EIGHT_EXPERT_STEADY_WIDE_N_SERVICE = (
    "metax_eight_expert_steady_fused_moe_wide_n_operand_pipeline")
_METAX_EIGHT_EXPERT_STEADY_K192_N512_W1_SERVICE = (
    "metax_eight_expert_steady_k192_n512_fused_moe_w1_operand_pipeline")
_METAX_EIGHT_EXPERT_68_ACTIVE_72_MAX_W1_SERVICE = (
    "metax_eight_expert_68_active_72_max_fused_moe_w1_operand_pipeline")
_METAX_EIGHT_EXPERT_68_ACTIVE_72_MAX_W2_SERVICE = (
    "metax_eight_expert_68_active_72_max_fused_moe_w2_operand_pipeline")
_METAX_EIGHT_EXPERT_68_ACTIVE_72_MAX_K128_N448_W1_SERVICE = (
    "metax_eight_expert_68_active_72_max_k128_n448_"
    "fused_moe_w1_operand_pipeline")
_METAX_EIGHT_EXPERT_68_ACTIVE_72_MAX_K448_N64_W2_SERVICE = (
    "metax_eight_expert_68_active_72_max_k448_n64_"
    "fused_moe_w2_operand_pipeline")
_METAX_E32_32_ACTIVE_48_MAX_W1_SERVICE = (
    "metax_e32_32_active_48_max_fused_moe_w1_operand_pipeline")
_METAX_E32_32_ACTIVE_48_MAX_W2_SERVICE = (
    "metax_e32_32_active_48_max_fused_moe_w2_operand_pipeline")
_METAX_E32_47_ACTIVE_64_MAX_W1_SERVICE = (
    "metax_e32_47_active_64_max_fused_moe_w1_operand_pipeline")
_METAX_E32_47_ACTIVE_64_MAX_W2_SERVICE = (
    "metax_e32_47_active_64_max_fused_moe_w2_operand_pipeline")
_METAX_E32_78_ACTIVE_96_MAX_W1_SERVICE = (
    "metax_e32_78_active_96_max_fused_moe_w1_operand_pipeline")
_METAX_E32_78_ACTIVE_96_MAX_W2_SERVICE = (
    "metax_e32_78_active_96_max_fused_moe_w2_operand_pipeline")
_METAX_E32_143_ACTIVE_160_MAX_W1_SERVICE = (
    "metax_e32_143_active_160_max_fused_moe_w1_operand_pipeline")
_METAX_E32_143_ACTIVE_160_MAX_W2_SERVICE = (
    "metax_e32_143_active_160_max_fused_moe_w2_operand_pipeline")
_METAX_E256_LONG_LIFETIME_LONG_K_SERVICE = (
    "metax_e256_long_lifetime_fused_moe_long_k_operand_pipeline")
_METAX_E256_LONG_LIFETIME_WIDE_N_SERVICE = (
    "metax_e256_long_lifetime_fused_moe_wide_n_operand_pipeline")
_METAX_E256_LONG_LIFETIME_MID_W1_SERVICE = (
    "metax_e256_long_lifetime_mid_fused_moe_w1_operand_pipeline")
_METAX_E256_LONG_LIFETIME_MID_W2_SERVICE = (
    "metax_e256_long_lifetime_mid_fused_moe_w2_operand_pipeline")
_METAX_E512_DENSE_TEN_TO_ELEVEN_TILE_W1_SERVICE = (
    "metax_e512_dense_ten_to_eleven_tile_fused_moe_w1_operand_pipeline")
_METAX_E512_DENSE_TEN_TO_ELEVEN_TILE_W2_SERVICE = (
    "metax_e512_dense_ten_to_eleven_tile_fused_moe_w2_operand_pipeline")
_METAX_E512_DENSE_LARGE_W2_SERVICE = (
    "metax_e512_dense_activation_refreshed_large_w2_operand_pipeline")
_METAX_E512_1010_ACTIVE_1144_MAX_W2_SERVICE = (
    "metax_e512_1010_active_1144_max_fused_moe_w2_operand_pipeline")
_METAX_E128_LONG_LIFETIME_W1_SERVICE = (
    "metax_e128_long_lifetime_fused_moe_w1_operand_pipeline")
_METAX_E128_LONG_LIFETIME_W2_SERVICE = (
    "metax_e128_long_lifetime_fused_moe_w2_operand_pipeline")
_METAX_E128_DEEP_W2_SERVICE = (
    "metax_e128_deep_fused_moe_w2_operand_pipeline")
_METAX_E128_EIGHT_TILE_W1_SERVICE = (
    "metax_e128_eight_tile_fused_moe_w1_operand_pipeline")
_METAX_E128_EIGHT_TILE_W2_SERVICE = (
    "metax_e128_eight_tile_fused_moe_w2_operand_pipeline")
_METAX_E128_TOPK16_EIGHT_TILE_W1_SERVICE = (
    "metax_e128_topk16_eight_tile_fused_moe_w1_operand_pipeline")
_METAX_E128_EIGHT_TILE_WIDE_N_W2_SERVICE = (
    "metax_e128_eight_tile_wide_n_fused_moe_w2_operand_pipeline")
_METAX_EIGHT_EXPERT_TWELVE_TILE_W2_SERVICE = (
    "metax_eight_expert_twelve_tile_fused_moe_w2_operand_pipeline")
_METAX_EIGHT_EXPERT_TWELVE_TILE_DEEP_W2_SERVICE = (
    "metax_eight_expert_twelve_tile_deep_fused_moe_w2_operand_pipeline")
_METAX_EIGHT_EXPERT_TWELVE_TILE_K128_N448_W1_SERVICE = (
    "metax_eight_expert_twelve_tile_k128_n448_"
    "fused_moe_w1_operand_pipeline")
_METAX_EIGHT_EXPERT_TWELVE_TILE_K192_N512_W1_SERVICE = (
    "metax_eight_expert_twelve_tile_k192_n512_"
    "fused_moe_w1_operand_pipeline")
_METAX_EIGHT_EXPERT_TWENTY_ONE_TILE_W1_SERVICE = (
    "metax_eight_expert_twenty_one_tile_fused_moe_w1_operand_pipeline")
_METAX_EIGHT_EXPERT_TWENTY_ONE_TILE_W2_SERVICE = (
    "metax_eight_expert_twenty_one_tile_fused_moe_w2_operand_pipeline")
_METAX_EIGHT_EXPERT_TWENTY_ACTIVE_TWENTY_FOUR_MAX_W1_SERVICE = (
    "metax_eight_expert_twenty_active_twenty_four_max_fused_moe_w1_operand_pipeline")
_METAX_EIGHT_EXPERT_TWENTY_ACTIVE_TWENTY_FOUR_MAX_W2_SERVICE = (
    "metax_eight_expert_twenty_active_twenty_four_max_fused_moe_w2_operand_pipeline")
_METAX_E128_SPARSE_TWO_TILE_W1_SERVICE = (
    "metax_e128_sparse_two_tile_fused_moe_w1_operand_pipeline")
_METAX_E128_SPARSE_TWO_TILE_W2_SERVICE = (
    "metax_e128_sparse_two_tile_fused_moe_w2_operand_pipeline")
_METAX_E128_188_ACTIVE_254_MAX_W1_SERVICE = (
    "metax_e128_188_active_254_max_fused_moe_w1_operand_pipeline")
_METAX_E128_188_ACTIVE_254_MAX_W2_SERVICE = (
    "metax_e128_188_active_254_max_fused_moe_w2_operand_pipeline")
_METAX_E128_SINGLE_TILE_W1_SERVICE = (
    "metax_e128_single_tile_fused_moe_w1_operand_pipeline")
_METAX_E128_SINGLE_TILE_W2_SERVICE = (
    "metax_e128_single_tile_fused_moe_w2_operand_pipeline")
_METAX_E128_SINGLE_TILE_MID_W1_SERVICE = (
    "metax_e128_single_tile_mid_fused_moe_w1_operand_pipeline")
_METAX_E128_SINGLE_TILE_MID_W2_SERVICE = (
    "metax_e128_single_tile_mid_fused_moe_w2_operand_pipeline")
_METAX_E128_SINGLE_TILE_LARGE_W1_SERVICE = (
    "metax_e128_single_tile_large_fused_moe_w1_operand_pipeline")
_METAX_E128_SINGLE_TILE_LARGE_W2_SERVICE = (
    "metax_e128_single_tile_large_fused_moe_w2_operand_pipeline")
_METAX_E128_UPPER_TWO_TILE_W1_SERVICE = (
    "metax_e128_upper_two_tile_fused_moe_w1_operand_pipeline")
_METAX_E128_UPPER_TWO_TILE_W2_SERVICE = (
    "metax_e128_upper_two_tile_fused_moe_w2_operand_pipeline")
_METAX_E128_TOPK8_128_ACTIVE_190_MAX_W1_SERVICE = (
    "metax_e128_topk8_128_active_190_max_fused_moe_w1_operand_pipeline")
_METAX_E128_TOPK16_128_ACTIVE_190_MAX_W1_SERVICE = (
    "metax_e128_topk16_128_active_190_max_fused_moe_w1_operand_pipeline")
_METAX_E128_128_ACTIVE_190_MAX_W2_SERVICE = (
    "metax_e128_128_active_190_max_fused_moe_w2_operand_pipeline")
_METAX_E128_REPEATED_SOURCE_TOPK8_W1_SERVICE = (
    "metax_e128_repeated_source_topk8_fused_moe_w1_operand_pipeline")
_METAX_E128_REPEATED_SOURCE_TOPK16_W1_SERVICE = (
    "metax_e128_repeated_source_topk16_fused_moe_w1_operand_pipeline")
_METAX_E128_REPEATED_K24_N32_W2_SERVICE = (
    "metax_e128_repeated_k24_n32_fused_moe_w2_operand_pipeline")
_METAX_E256_EIGHT_TILE_LONG_K_SERVICE = (
    "metax_e256_eight_tile_fused_moe_long_k_operand_pipeline")
_METAX_E256_EIGHT_TILE_WIDE_N_SERVICE = (
    "metax_e256_eight_tile_fused_moe_wide_n_operand_pipeline")
_METAX_E256_EIGHT_TILE_MID_W1_SERVICE = (
    "metax_e256_eight_tile_mid_fused_moe_w1_operand_pipeline")
_METAX_E256_EIGHT_TILE_MID_W2_SERVICE = (
    "metax_e256_eight_tile_mid_fused_moe_w2_operand_pipeline")
_METAX_E256_FOUR_TILE_LONG_K_SERVICE = (
    "metax_e256_four_tile_fused_moe_long_k_operand_pipeline")
_METAX_E256_FOUR_TILE_WIDE_N_SERVICE = (
    "metax_e256_four_tile_fused_moe_wide_n_operand_pipeline")
_METAX_E256_FOUR_TILE_MID_LONG_K_SERVICE = (
    "metax_e256_four_tile_mid_fused_moe_long_k_operand_pipeline")
_METAX_E256_FOUR_TILE_MID_WIDE_N_SERVICE = (
    "metax_e256_four_tile_mid_fused_moe_wide_n_operand_pipeline")
_METAX_E128_FOUR_TILE_W1_SERVICE = (
    "metax_e128_four_tile_fused_moe_w1_operand_pipeline")
_METAX_E128_FOUR_TILE_W2_SERVICE = (
    "metax_e128_four_tile_fused_moe_w2_operand_pipeline")
_METAX_E128_FOUR_TILE_LARGE_W1_SERVICE = (
    "metax_e128_four_tile_large_fused_moe_w1_operand_pipeline")
_METAX_E128_FOUR_TILE_LARGE_W2_SERVICE = (
    "metax_e128_four_tile_large_fused_moe_w2_operand_pipeline")
_METAX_E256_UPPER_TWO_TILE_LONG_K_SERVICE = (
    "metax_e256_upper_two_tile_fused_moe_long_k_operand_pipeline")
_METAX_E256_UPPER_TWO_TILE_WIDE_N_SERVICE = (
    "metax_e256_upper_two_tile_fused_moe_wide_n_operand_pipeline")
_METAX_E256_SINGLE_TILE_W1_SERVICE = (
    "metax_e256_single_tile_fused_moe_w1_operand_pipeline")
_METAX_E256_SINGLE_TILE_W2_SERVICE = (
    "metax_e256_single_tile_fused_moe_w2_operand_pipeline")
_METAX_E256_SINGLE_TILE_MID_DEEP_W1_SERVICE = (
    "metax_e256_single_tile_mid_deep_fused_moe_w1_operand_pipeline")
_METAX_E256_SINGLE_TILE_MID_DEEP_W2_SERVICE = (
    "metax_e256_single_tile_mid_deep_fused_moe_w2_operand_pipeline")
_METAX_E256_SINGLE_TILE_LARGE_W1_SERVICE = (
    "metax_e256_single_tile_large_fused_moe_w1_operand_pipeline")
_METAX_E256_SINGLE_TILE_LARGE_W2_SERVICE = (
    "metax_e256_single_tile_large_fused_moe_w2_operand_pipeline")
_METAX_E256_SINGLE_TILE_LARGE_DEEP_W1_SERVICE = (
    "metax_e256_single_tile_large_deep_fused_moe_w1_operand_pipeline")
_METAX_E256_SINGLE_TILE_LARGE_DEEP_W2_SERVICE = (
    "metax_e256_single_tile_large_deep_fused_moe_w2_operand_pipeline")
_METAX_E512_SINGLE_TILE_W1_SERVICE = (
    "metax_e512_single_tile_fused_moe_w1_operand_pipeline")
_METAX_E512_SINGLE_TILE_W2_SERVICE = (
    "metax_e512_single_tile_fused_moe_w2_operand_pipeline")
_METAX_BM16_E512_ALL_ACTIVE_SHORT_QUEUE_W1_SERVICE = (
    "metax_bm16_e512_521_active_800_max_fused_moe_w1_operand_pipeline")
_METAX_BM16_E512_ALL_ACTIVE_SHORT_QUEUE_W2_SERVICE = (
    "metax_bm16_e512_521_active_800_max_fused_moe_w2_operand_pipeline")
_METAX_BM64_E512_ALL_ACTIVE_SINGLE_TILE_W1_SERVICE = (
    "metax_bm64_e512_512_active_664_max_fused_moe_w1_operand_pipeline")
_METAX_BM64_E512_ALL_ACTIVE_SINGLE_TILE_W2_SERVICE = (
    "metax_bm64_e512_512_active_664_max_fused_moe_w2_operand_pipeline")
_METAX_BM16_ACTIVE_GRID_WIDE_N_SERVICE = (
    "metax_bm16_active_grid_fused_moe_wide_n_operand_pipeline")
_METAX_BM16_E256_SIXTEEN_ACTIVE_W2_SERVICE = (
    "metax_bm16_e256_sixteen_active_fused_moe_w2_operand_pipeline")
_METAX_BM16_E256_SIXTEEN_ACTIVE_DEEP_W2_SERVICE = (
    "metax_bm16_e256_sixteen_active_deep_"
    "fused_moe_w2_operand_pipeline")
_METAX_BM16_SPARSE_PADDED_W2_SERVICE = (
    "metax_bm16_sparse_padded_fused_moe_w2_operand_pipeline")
_METAX_BM16_E512_SPARSE_PADDED_W2_SERVICE = (
    "metax_bm16_e512_sparse_padded_fused_moe_w2_operand_pipeline")
_METAX_BM16_E512_FORTY_ACTIVE_W1_SERVICE = (
    "metax_bm16_e512_forty_active_fused_moe_w1_operand_pipeline")
_METAX_BM16_E512_FORTY_ACTIVE_W2_SERVICE = (
    "metax_bm16_e512_forty_active_fused_moe_w2_operand_pipeline")
_METAX_BM16_E512_FORTY_ACTIVE_K8_N64_W2_SERVICE = (
    "metax_bm16_e512_forty_active_k8_n64_fused_moe_w2_operand_pipeline")
_METAX_BM16_E512_75_ACTIVE_80_MAX_W1_SERVICE = (
    "metax_bm16_e512_75_active_80_max_fused_moe_w1_operand_pipeline")
_METAX_BM16_E512_75_ACTIVE_485_MAX_W2_SERVICE = (
    "metax_bm16_e512_75_active_485_max_fused_moe_w2_operand_pipeline")
_METAX_BM16_E512_TWENTY_ACTIVE_W1_SERVICE = (
    "metax_bm16_e512_twenty_active_fused_moe_w1_operand_pipeline")
_METAX_BM16_E512_TWENTY_ACTIVE_W2_SERVICE = (
    "metax_bm16_e512_twenty_active_fused_moe_w2_operand_pipeline")
_METAX_BM16_E512_TWENTY_ACTIVE_K8_N64_W2_SERVICE = (
    "metax_bm16_e512_twenty_active_k8_n64_fused_moe_w2_operand_pipeline")
_METAX_BM16_E512_TEN_ACTIVE_W1_SERVICE = (
    "metax_bm16_e512_ten_active_fused_moe_w1_operand_pipeline")
_METAX_BM16_E512_TEN_ACTIVE_W2_SERVICE = (
    "metax_bm16_e512_ten_active_fused_moe_w2_operand_pipeline")
_METAX_BM16_E512_143_ACTIVE_490_MAX_W1_SERVICE = (
    "metax_bm16_e512_143_active_490_max_fused_moe_w1_operand_pipeline")
_METAX_BM16_E512_143_ACTIVE_490_MAX_W2_SERVICE = (
    "metax_bm16_e512_143_active_490_max_fused_moe_w2_operand_pipeline")
_METAX_BM16_E512_MID_SPARSE_W1_SERVICE = (
    "metax_bm16_e512_mid_sparse_fused_moe_w1_operand_pipeline")
_METAX_BM16_E512_MID_SPARSE_W2_SERVICE = (
    "metax_bm16_e512_mid_sparse_fused_moe_w2_operand_pipeline")
_METAX_BM16_E256_SPARSE_COLLIDING_W1_SERVICE = (
    "metax_bm16_e256_sparse_colliding_fused_moe_w1_operand_pipeline")
_METAX_BM16_E256_SPARSE_COLLIDING_W2_SERVICE = (
    "metax_bm16_e256_sparse_colliding_fused_moe_w2_operand_pipeline")
_METAX_BM16_E256_106_ACTIVE_248_MAX_W1_SERVICE = (
    "metax_bm16_e256_106_active_248_max_fused_moe_w1_operand_pipeline")
_METAX_BM16_E256_106_ACTIVE_248_MAX_W2_SERVICE = (
    "metax_bm16_e256_106_active_248_max_fused_moe_w2_operand_pipeline")
_METAX_BM16_31_ACTIVE_32_MAX_W1_SERVICE = (
    "metax_bm16_31_active_32_max_fused_moe_w1_operand_pipeline")
_METAX_BM16_E128_31_ACTIVE_W2_SERVICE = (
    "metax_bm16_e128_31_active_fused_moe_w2_operand_pipeline")
_METAX_BM16_E128_53_ACTIVE_64_MAX_W1_SERVICE = (
    "metax_bm16_e128_53_active_64_max_fused_moe_w1_operand_pipeline")
_METAX_BM16_E128_53_ACTIVE_124_MAX_W2_SERVICE = (
    "metax_bm16_e128_53_active_124_max_fused_moe_w2_operand_pipeline")
_METAX_BM16_E128_TOPK8_16_ACTIVE_16_MAX_W1_SERVICE = (
    "metax_bm16_e128_topk8_16_active_16_max_"
    "fused_moe_w1_operand_pipeline")
_METAX_BM16_E128_TOPK8_16_ACTIVE_121_MAX_W2_SERVICE = (
    "metax_bm16_e128_topk8_16_active_121_max_"
    "fused_moe_w2_operand_pipeline")
_METAX_BM16_E128_TOPK16_16_ACTIVE_121_MAX_W2_SERVICE = (
    "metax_bm16_e128_topk16_16_active_121_max_"
    "fused_moe_w2_operand_pipeline")
_METAX_BM16_E128_TOPK16_16_ACTIVE_16_MAX_W1_SERVICE = (
    "metax_bm16_e128_topk16_16_active_16_max_"
    "fused_moe_w1_operand_pipeline")
_METAX_BM16_E128_TOPK16_152_MAX_W1_SERVICE = (
    "metax_bm16_e128_topk16_152_max_fused_moe_w1_operand_pipeline")
_METAX_BM16_E128_TOPK16_152_MAX_W2_SERVICE = (
    "metax_bm16_e128_topk16_152_max_fused_moe_w2_operand_pipeline")
_METAX_BM16_E128_TOPK16_64_MAX_W1_SERVICE = (
    "metax_bm16_e128_topk16_64_max_fused_moe_w1_operand_pipeline")
_METAX_BM16_E128_TOPK16_124_MAX_W2_SERVICE = (
    "metax_bm16_e128_topk16_124_max_fused_moe_w2_operand_pipeline")
_METAX_BM16_E128_TOPK16_128_MAX_W1_SERVICE = (
    "metax_bm16_e128_topk16_128_max_fused_moe_w1_operand_pipeline")
_METAX_BM16_E128_TOPK16_128_MAX_W2_SERVICE = (
    "metax_bm16_e128_topk16_128_max_fused_moe_w2_operand_pipeline")
_METAX_BM16_E128_TOPK16_136_MAX_W1_SERVICE = (
    "metax_bm16_e128_topk16_136_max_fused_moe_w1_operand_pipeline")
_METAX_BM16_E128_TOPK16_136_MAX_W2_SERVICE = (
    "metax_bm16_e128_topk16_136_max_fused_moe_w2_operand_pipeline")
_METAX_BM16_E128_TOPK16_184_MAX_W1_SERVICE = (
    "metax_bm16_e128_topk16_184_max_fused_moe_w1_operand_pipeline")
_METAX_BM16_E128_TOPK16_184_MAX_W2_SERVICE = (
    "metax_bm16_e128_topk16_184_max_fused_moe_w2_operand_pipeline")
_METAX_BM16_E128_TOPK16_248_MAX_W1_SERVICE = (
    "metax_bm16_e128_topk16_248_max_fused_moe_w1_operand_pipeline")
_METAX_BM16_E128_TOPK16_248_MAX_W2_SERVICE = (
    "metax_bm16_e128_topk16_248_max_fused_moe_w2_operand_pipeline")
_METAX_BM16_FOUR_ACTIVE_MID_K_W1_SERVICE = (
    "metax_bm16_four_active_mid_k_fused_moe_w1_operand_pipeline")
_METAX_BM16_FOUR_ACTIVE_MID_K_W2_SERVICE = (
    "metax_bm16_four_active_mid_k_fused_moe_w2_operand_pipeline")
_METAX_BM16_E128_EIGHT_ACTIVE_MID_K_W1_SERVICE = (
    "metax_bm16_e128_eight_active_mid_k_fused_moe_w1_operand_pipeline")
_METAX_BM16_E128_EIGHT_ACTIVE_MID_K_W2_SERVICE = (
    "metax_bm16_e128_eight_active_mid_k_fused_moe_w2_operand_pipeline")
_METAX_BM16_EIGHT_ACTIVE_MID_K_W2_SERVICE = (
    "metax_bm16_eight_active_mid_k_fused_moe_w2_operand_pipeline")
_METAX_BM16_E32_SEVEN_ACTIVE_MID_K_W1_SERVICE = (
    "metax_bm16_e32_seven_active_mid_k_fused_moe_w1_operand_pipeline")
_METAX_BM16_E32_SEVEN_ACTIVE_MID_K_W2_SERVICE = (
    "metax_bm16_e32_seven_active_mid_k_fused_moe_w2_operand_pipeline")
_METAX_BM64_E32_32_ACTIVE_36_MAX_W1_SERVICE = (
    "metax_bm64_e32_32_active_36_max_fused_moe_w1_operand_pipeline")
_METAX_BM64_E32_32_ACTIVE_36_MAX_W2_SERVICE = (
    "metax_bm64_e32_32_active_36_max_fused_moe_w2_operand_pipeline")
_METAX_BM64_E32_32_ACTIVE_40_MAX_W1_SERVICE = (
    "metax_bm64_e32_32_active_40_max_fused_moe_w1_operand_pipeline")
_METAX_BM64_E32_32_ACTIVE_40_MAX_W2_SERVICE = (
    "metax_bm64_e32_32_active_40_max_fused_moe_w2_operand_pipeline")
_GROUPED_OPERAND_STREAM_COUNTS = (1, 2, 4, 8)
_CANN_OPERAND_A_L2_HIT_SERVICE = (
    "cann_grouped_moe_operand_a_l2_hit")
_CANN_OPERAND_A_DRAM_MISS_SERVICE = (
    "cann_grouped_moe_operand_a_dram_miss")
_CANN_OPERAND_B_L2_HIT_SERVICE = (
    "cann_grouped_moe_operand_b_l2_hit")
_CANN_OPERAND_B_K2880_STRIDE_L2_HIT_SERVICE = (
    "cann_grouped_moe_operand_b_k2880_stride_l2_hit")
_CANN_OPERAND_B_DRAM_MISS_SERVICE = (
    "cann_grouped_moe_operand_b_dram_miss")
_CANN_OPERAND_B_K2880_STRIDED_DRAM_MISS_SERVICE = (
    "cann_grouped_moe_operand_b_k2880_strided_dram_miss")
_CANN_OPERAND_B_K6144_M1_DRAM_MISS_SERVICE = (
    "cann_grouped_moe_operand_b_k6144_m1_dram_miss")
_CANN_GROUPED_K_OUTER_BASE_TILES = 4


def _projection(kernel: KernelSpec) -> Tuple[str, int, int, int]:
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import fused_moe_projection
    return fused_moe_projection(kernel)


def _tile(kernel: KernelSpec) -> Tuple[int, int, int]:
    tiling = kernel.launch.tiling
    if tiling is None or not {"m", "n", "k"}.issubset(tiling.tile_shape):
        raise ValueError("FUSED_MOE requires m/n/k tiling in LaunchConfig")
    return tuple(int(tiling.tile_shape[name]) for name in ("m", "n", "k"))


def _routing(kernel: KernelSpec):
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import fused_moe_routing
    return fused_moe_routing(kernel)


def _gpu_uses_naive_assignment(kernel):
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe_naive import has_h200_bf16_controls, h200_bf16_naive
    return has_h200_bf16_controls(kernel) and h200_bf16_naive(kernel)


def _gpu_valid_tile_rows(kernel, counts):
    """Keep token-wise routes separate when the source skips expert sorting."""
    if _gpu_uses_naive_assignment(kernel):
        return (1,) * sum(counts)
    tm, _, _ = _tile(kernel)
    return tuple(min(tm, count - start) for count in counts if count
                 for start in range(0, count, tm))


def grouped_dot_operations(m_tiles, tile_m, tile_n, tile_k, projection_k, projection_n):
    """A masked Triton dot still executes all M, N and K lanes."""
    return (2 * m_tiles * tile_m * (math.ceil(projection_k / tile_k) * tile_k)
            * math.ceil(projection_n / tile_n) * tile_n)


def _source_routed_weight_program(kernel: KernelSpec) -> Optional[bool]:
    """Select the router epilogue of the source-bound capture or deployment."""
    if MACA_BF16_W1_ROUTER_PROGRAM in kernel.launch.parameters:
        return kernel.variant == "w1"
    parameter = SOURCE_FUSED_MOE_W2_ROUTED_WEIGHT_PROGRAM_PARAMETER
    if parameter not in kernel.launch.parameters:
        return None
    raw_invocations = kernel.launch.parameters[parameter]
    if (isinstance(raw_invocations, bool)
            or not isinstance(raw_invocations, (int, float))
            or not float(raw_invocations).is_integer()):
        raise TypeError(
            "FUSED_MOE source W2 routed-weight program must be an integer")
    program_selected = int(raw_invocations)
    if program_selected not in (0, 1):
        raise ValueError(
            "FUSED_MOE source W2 routed-weight program must be zero or one")
    variant = kernel.variant.lower()
    if program_selected == 0 and variant != "w1":
        raise ValueError(
            "FUSED_MOE absent W2 routed-weight program is valid only for W1")
    if program_selected == 1 and variant != "w2":
        raise ValueError(
            "FUSED_MOE W2 routed-weight program is valid only for W2")
    return bool(program_selected)


def _has_h200_fp32_router_epilogue(kernel):
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe_naive import has_h200_bf16_controls
    return (kernel.variant == "w2" and has_h200_bf16_controls(kernel)
            and _source_routed_weight_program(kernel) is True)


def _source_routed_weight_scale_operations(
        kernel: KernelSpec, *, routed_rows: float,
        projection_n: int) -> float:
    """The selected projection multiplies its accumulator before the BF16 store."""
    program_selected = _source_routed_weight_program(kernel)
    if not program_selected or _has_h200_fp32_router_epilogue(kernel):
        return 0.0
    if routed_rows < 0.0:
        raise ValueError("FUSED_MOE routed rows cannot be negative")
    if projection_n <= 0:
        raise ValueError("FUSED_MOE routed-weight scale needs positive N")
    return routed_rows * float(projection_n)


def _source_bf16_w2_router_epilogue_work(kernel: KernelSpec, *, router_weight_bytes: int):
    """Source-only diagnostic work for the BF16 pointer-path W2 epilogue.

    vLLM fused_experts_impl defaults apply_router_weight_on_input=False;
    its W2 reads each route weight once per N program, multiplies the FP32
    accumulator, then casts/stores. The caller must bind that dispatch and
    the router tensor's actual element size; BF16 operands do not imply a
    BF16 router tensor.

    Return logical ingress bytes, unique footprint bytes and padded scalar
    multiplications. The unique footprint is an optimistic DRAM floor, not
    a cache observation. The FP32 scalar instruction capacity is distinct
    from FLOPs at the FMA resource's advertised two-FLOP instruction rate.
    """
    if kernel.dtype != "bf16" or kernel.variant != "w2":
        raise ValueError("source router epilogue requires BF16 W2")
    if (isinstance(router_weight_bytes, bool) or not isinstance(router_weight_bytes, int)
            or router_weight_bytes not in (2, 4)):
        raise ValueError("source router tensor requires bound two/four-byte elements")
    _, local_counts = _routing(kernel)
    tm, tn, _ = _tile(kernel)
    _, _, _, n = _projection(kernel)
    n_tiles = math.ceil(n / tn)
    ctas = len(_gpu_valid_tile_rows(kernel, local_counts)) * n_tiles
    unique_bytes = sum(local_counts) * router_weight_bytes
    return unique_bytes * n_tiles, unique_bytes, ctas * tm * tn


def _aligned_rank_projection(kernel, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import has_native_grouped_moe_controls, has_prepared_bf16_projection
    return (has_prepared_bf16_projection(kernel)
            or (kernel.attributes["expert_parallel_size"] > 1
                and hardware.supports_source_contract("aligned_local_expert_projection")
                and has_native_grouped_moe_controls(kernel, hardware)))


def _attach_gpu_bf16_w2_router_epilogue(inp, kernel, hardware, *, issued_only=False):
    """Attach the source W2 BF16 router read and FP32 output multiply."""
    marked = _has_h200_fp32_router_epilogue(kernel)
    if not marked and (hardware.kernel_memory_model != "gpu_mshr" or kernel.dtype != "bf16"
            or kernel.variant != "w2" or _source_routed_weight_program(kernel) is not None):
        return inp, 0
    aligned_rank = _aligned_rank_projection(kernel, hardware)
    if not marked and kernel.launch.algorithm != "triton_grouped_gemm:w2":
        if not (issued_only or aligned_rank) or kernel.launch.algorithm not in (
                "triton_fused_moe_w2", "vllm_0_11_sm90_unquantized_w2",
                "vllm_0_30_sm90_unquantized_aligned_w2"):
            return inp, 0
    # The observed BF16 runner casts top-k weights to the operand dtype.
    # A deployment can instead bind FP32 top-k weights in its source view.
    router_bytes = 2 if not marked and kernel.launch.algorithm == "triton_grouped_gemm:w2" else 4
    ingress, unique, multiplies = _source_bf16_w2_router_epilogue_work(
        kernel, router_weight_bytes=router_bytes)
    if issued_only or aligned_rank:
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import native_grouped_router_weight_traffic
        if native_grouped_router_weight_traffic(kernel) != (ingress, unique):
            raise ValueError("Grouped W2 weight traffic disagrees with the selected router view")
    if not multiplies:
        if ingress or unique or any(_routing(kernel)[1]):
            raise ValueError("Only a rank with no local W2 routes can skip its router epilogue")
        return inp, 0
    plan = inp.pipeline_plan
    # The aggregate model retains separate activation/weight paths when no
    # source-bound resident pipeline is available. It still executes the
    # same router read and scalar multiply; a merged operand path is only
    # the representation used by the detailed pipeline.
    operand_paths = tuple(path for path in inp.memory_paths
        if path.access_kind == "read" and path.name not in ("source_router_weight_read", "routing_control_read"))
    operand_names = tuple(path.name for path in operand_paths)
    if operand_names == ("operand_read",):
        operand, = operand_paths
    elif plan is None and operand_names == ("activation_read", "weight_read"):
        operand = operand_paths[0]
    else:
        raise ValueError("router epilogue requires a declared merged or split operand read")
    read = dataclasses.replace(
        _grouped_memory_path(operand, "source_router_weight_read", "read", ingress, unique),
        source=MemorySourceDemand(inp.active_units, 1.0, None, None))
    recurrent = (
        isinstance(plan, PipelineWorkPlan)
        and all(isinstance(task, PipelineTaskProgramDemand) for task in plan.tasks))
    single_panel = (
        isinstance(plan, PipelineWorkPlan) and len(plan.tasks) == 1
        and plan.tasks[0].name == "single_panel_aggregate")
    if recurrent:
        tasks = inp.work_blocks
        after = attach_recurrent_matmul_scalar_epilogue(
            inp, task_count=tasks, read_path=read,
            scalar_multiplications=multiplies, prefetch_read=not marked)
        if aligned_rank:
            after = dataclasses.replace(after, demand_per_resource={
                **after.demand_per_resource, "xbar": after.demand_per_resource["xbar"] + ingress})
    elif single_panel:
        after = attach_single_panel_prefetched_scalar_epilogue(
            inp, read_path=read, scalar_multiplications=multiplies)
    elif plan is None or (aligned_rank and isinstance(plan, GpuGroupedGemmPipelineEnvelopeDemand)):
        # The envelope describes A/B rounds alone. The epilogue still uses
        # the aggregate scalar pipe and a separate read outside that ring.
        after = _attach_aggregate_bf16_w2_router_epilogue(
            inp, read, multiplies, account_xbar=issued_only or aligned_rank,
            wave_efficiency=inp.wave_efficiency if aligned_rank else 1.0)
    else:
        return dataclasses.replace(
            inp, limitations=inp.limitations + (
                "h200_w2_router_epilogue_plan_unbound",)), 0
    after.phase_ledger.validate_conservation(
        after.compute_demands, after.memory_paths)
    return after, unique


def _attach_aggregate_bf16_w2_router_epilogue(inp, read, multiplies, *, account_xbar, wave_efficiency):
    """Conserve router work in the existing schedule-free aggregate model."""
    if (any(d.resource_role == "compute_fma" for d in inp.compute_demands)
            or inp.demand_per_resource["compute_fma"] != 0
            or "compute_fma" in inp.resource_time_overrides_ns
            or any(path.name == read.name for path in inp.memory_paths)):
        raise ValueError("aggregate router epilogue requires unassigned scalar work")
    ledger = inp.phase_ledger
    if (ledger is None or ledger.phases[-1].name != "output_writeback"
            or any(phase.name == "source_scalar_epilogue_read" for phase in ledger.phases)):
        raise ValueError("aggregate router epilogue requires the original output ledger")
    demand = dict(inp.demand_per_resource)
    demand["compute_fma"] = float(multiplies)
    for node in read.nodes:
        demand[node.resource_role] += node.bytes
        if account_xbar and node.resource_role == "l2_cache":
            demand["xbar"] += node.bytes
    output = ledger.phases[-1]
    conversion = (ledger.phases[-2] if len(ledger.phases) >= 2
                  and ledger.phases[-2].name == "output_conversion" else None)
    anchor = output if conversion is None else conversion
    read_phase = AnalyticalPhase("source_scalar_epilogue_read", (), (),
        tuple(PhaseMemoryDemand(read.name, node.resource_role, node.bytes)
              for node in read.nodes))
    multiply = AnalyticalPhase("source_scalar_epilogue_multiply",
        (read_phase.name,) + anchor.predecessors,
        (PhaseComputeDemand("compute_fma", "FP32_scalar_row_multiply", float(multiplies)),), ())
    if conversion is None:
        phases = ledger.phases[:-1] + (read_phase, multiply,
            dataclasses.replace(output, predecessors=(multiply.name,)))
    else:
        phases = ledger.phases[:-2] + (read_phase, multiply,
            dataclasses.replace(conversion, predecessors=(multiply.name,)), output)
    return dataclasses.replace(inp, demand_per_resource=demand,
        compute_demands=inp.compute_demands + (
            ComputeDemand("compute_fma", float(multiplies), 0.5, wave_efficiency),),
        memory_paths=inp.memory_paths + (read,),
        phase_ledger=dataclasses.replace(ledger, phases=phases),
        limitations=inp.limitations + (
            "source_scalar_row_epilogue_after_matrix_before_output",
            "source_router_epilogue_uses_aggregate_resource_capacities_without_cta_schedule",))


def _add_grouped_routing_control_reads(inp, kernel, hardware, *, issued_only):
    """Aggregate Triton dispatch metadata with operand ingress."""
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import (
        has_native_grouped_moe_controls, native_grouped_control_read_bytes)

    if _aligned_rank_projection(kernel, hardware):
        # Every CTA reads the padded count, including those that return
        # early. Do not fold these reads into a typed local A/B service.
        ingress, unique = native_grouped_control_read_bytes(kernel)
        output, = (p for p in inp.memory_paths if p.name == "output_write")
        control = _grouped_memory_path(output, "routing_control_read", "read", ingress, unique)
        units = min(inp.grid_size, hardware.num_compute_units)
        control = dataclasses.replace(control, source=dataclasses.replace(control.source, active_units=units))
        return _with_routing_traffic(inp, ingress, unique, (control, *inp.memory_paths),
            "rank_dispatch_controls_separate_from_local_operand_service"), unique
    if not issued_only and (kernel.attributes["expert_parallel_size"] != 1
            or not hardware.supports_source_contract("maca_grouped_expert_control_reads")
            or not has_native_grouped_moe_controls(kernel, hardware)):
        return inp, 0
    ingress, unique = native_grouped_control_read_bytes(kernel)
    return _with_grouped_control_reads(inp, ingress, unique, naive=_gpu_uses_naive_assignment(kernel)), unique


def _with_grouped_control_reads(inp, ingress, unique, *, naive):
    # Same cold unique-footprint approximation as the existing router-weight
    # stream. The metadata is required for address generation before the dot.
    # The typed matrix operand service still covers the A/B payload alone.
    operand, = (path for path in inp.memory_paths
                if path.name in ("operand_read", "activation_read"))
    extra = {"l2_cache": ingress, "dram": unique}
    if {node.resource_role for node in operand.nodes} != set(extra):
        raise ValueError("Grouped routing input needs both L2 and DRAM reads")
    nodes = tuple(
        dataclasses.replace(
            node, bytes=node.bytes + extra[node.resource_role],
            transactions=node.transactions + extra[node.resource_role] / node.transaction_bytes)
        for node in operand.nodes)
    combined = dataclasses.replace(
        operand, nodes=nodes, initial_transactions=nodes[0].transactions)
    return _with_routing_traffic(inp, ingress, unique,
        tuple(combined if path is operand else path for path in inp.memory_paths),
        "tokenwise_routing_control_reads_aggregated_with_operand_ingress" if naive
        else "aligned_routing_control_reads_aggregated_with_operand_ingress")


def _with_routing_traffic(inp, ingress, unique, paths, limitation):
    demand = dict(inp.demand_per_resource)
    demand["l2_cache"] += ingress
    demand["xbar"] += ingress
    demand["dram"] += unique
    return dataclasses.replace(inp, demand_per_resource=demand, memory_paths=paths,
        limitations=inp.limitations + (limitation,))


def _source_routed_weight_read_traffic(
        kernel: KernelSpec, *, routed_rows: float,
        n_tiles: int) -> Tuple[float, float]:
    """Read each valid router value once per N tile after the dot product."""
    program_selected = _source_routed_weight_program(kernel)
    if not program_selected or _has_h200_fp32_router_epilogue(kernel):
        return 0.0, 0.0
    if routed_rows < 0.0:
        raise ValueError("FUSED_MOE routed rows cannot be negative")
    if n_tiles <= 0:
        raise ValueError("FUSED_MOE routed-weight read needs output tiles")
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import native_grouped_router_weight_traffic
    router_weight_bytes = 2 if MACA_BF16_W1_ROUTER_PROGRAM in kernel.launch.parameters else 4
    source=native_grouped_router_weight_traffic(kernel)
    if source is not None:
        ingress,compulsory=source
        if ingress!=compulsory*float(n_tiles) or compulsory!=float(routed_rows)*router_weight_bytes:
            raise ValueError('Source router-weight requests disagree with actual routed/N tile geometry')
        return float(ingress),float(compulsory)
    compulsory = routed_rows * router_weight_bytes
    return compulsory * float(n_tiles), compulsory


def _validate_expert_parallel_launch(kernel: KernelSpec) -> None:
    expert_parallel_size = int(kernel.attributes["expert_parallel_size"])
    if expert_parallel_size == 1:
        return
    parameters = kernel.launch.parameters
    if "expert_parallel_size" not in parameters:
        raise NotImplementedError(
            "FUSED_MOE expert-parallel launch is not source-backed")
    launch_value = parameters["expert_parallel_size"]
    if (isinstance(launch_value, bool)
            or not isinstance(launch_value, (int, float))
            or not float(launch_value).is_integer()):
        raise ValueError(
            "FUSED_MOE launch expert_parallel_size must be an integer")
    if int(launch_value) != expert_parallel_size:
        raise ValueError(
            "FUSED_MOE launch expert_parallel_size disagrees with the "
            "KernelSpec")


@dataclass(frozen=True)
class _CannGroupedMatmulWork:
    tensor_operations: int
    worker_count: int
    expert_group_count: int
    routed_rows: int
    populated_m_tiles: int
    n_tiles: int


@dataclass(frozen=True)
class _CannGroupedMatmulTraffic:
    """Source-derived AIC interfaces and unique GM footprint, in bytes."""

    activation_l2_read_bytes: float
    weight_l2_read_bytes: float
    output_l2_write_bytes: float
    dram_read_bytes: float
    dram_write_bytes: float

    @property
    def l2_read_bytes(self) -> float:
        return self.activation_l2_read_bytes + self.weight_l2_read_bytes

    @property
    def l2_total_bytes(self) -> float:
        return self.l2_read_bytes + self.output_l2_write_bytes

    @property
    def dram_total_bytes(self) -> float:
        return self.dram_read_bytes + self.dram_write_bytes


@dataclass(frozen=True)
class _CannGroupedOperandResidency:
    """Source-ordered full-tile service classes and all operand bytes."""

    a_hits_by_worker: Tuple[int, ...]
    a_misses_by_worker: Tuple[int, ...]
    b_hits_by_worker: Tuple[int, ...]
    b_misses_by_worker: Tuple[int, ...]
    pair_hit_hit_by_worker: Tuple[int, ...]
    pair_hit_miss_by_worker: Tuple[int, ...]
    pair_miss_hit_by_worker: Tuple[int, ...]
    pair_miss_miss_by_worker: Tuple[int, ...]
    tile_classes_by_worker: Tuple[Tuple[Tuple[int, int, int], ...], ...]
    l2_read_bytes: int
    dram_read_bytes: int


@dataclass(frozen=True)
class _GpuGroupedGemmTraffic:
    """Operand-specific grouped-GEMM hierarchy traffic, in bytes."""

    activation_l2_read_bytes: float
    weight_l2_read_bytes: float
    routed_weight_l2_read_bytes: float
    output_l2_write_bytes: float
    activation_compulsory_read_bytes: float
    weight_compulsory_read_bytes: float
    routed_weight_compulsory_read_bytes: float
    activation_dram_read_bytes: float
    weight_dram_read_bytes: float
    routed_weight_dram_read_bytes: float
    output_dram_write_bytes: float

    @property
    def l2_read_bytes(self) -> float:
        return (
            self.activation_l2_read_bytes
            + self.weight_l2_read_bytes
            + self.routed_weight_l2_read_bytes)

    @property
    def l2_total_bytes(self) -> float:
        return self.l2_read_bytes + self.output_l2_write_bytes

    @property
    def dram_read_bytes(self) -> float:
        return (
            self.activation_dram_read_bytes
            + self.weight_dram_read_bytes
            + self.routed_weight_dram_read_bytes)

    @property
    def dram_total_bytes(self) -> float:
        return self.dram_read_bytes + self.output_dram_write_bytes

    @property
    def compulsory_bytes(self) -> float:
        return (
            self.activation_compulsory_read_bytes
            + self.weight_compulsory_read_bytes
            + self.routed_weight_compulsory_read_bytes
            + self.output_l2_write_bytes)


def _cann_mn_block_index(
        relative_block: int, block_dim_m: int,
        block_dim_n: int) -> Tuple[int, int]:
    """Mirror CANN 8.5.1 ``MNBlockIdxCompute`` for Ascend 910B."""

    if relative_block < 0 or relative_block >= block_dim_m * block_dim_n:
        raise ValueError("GroupedMatmul relative block is out of range")
    if block_dim_m <= 0 or block_dim_n <= 0:
        raise ValueError("GroupedMatmul block dimensions must be positive")
    threshold_block_num = 8
    if block_dim_m <= CANN_GROUPED_MATMUL_ROW_MAJOR_MAX_M_BLOCKS:
        return relative_block // block_dim_n, relative_block % block_dim_n

    threshold_m_dim_n = threshold_block_num * block_dim_n
    full_threshold_extent = (
        block_dim_m * block_dim_n // threshold_m_dim_n
        * threshold_m_dim_n)
    if relative_block >= full_threshold_extent:
        current_threshold_m = block_dim_m % threshold_block_num
    else:
        current_threshold_m = threshold_block_num
    if current_threshold_m <= 0:
        raise AssertionError("GroupedMatmul diagonal M threshold is empty")
    current_threshold_mn = current_threshold_m * threshold_block_num
    local_n_extent = (
        current_threshold_m * block_dim_n // current_threshold_mn
        * current_threshold_mn)
    if relative_block % threshold_m_dim_n >= local_n_extent:
        current_threshold_n = block_dim_n % threshold_block_num
    else:
        current_threshold_n = threshold_block_num
    if current_threshold_n <= 0:
        raise AssertionError("GroupedMatmul diagonal N threshold is empty")

    local_relative = (
        relative_block % threshold_m_dim_n % current_threshold_mn)
    m_index = (
        local_relative % current_threshold_m
        + relative_block // threshold_m_dim_n * threshold_block_num)
    n_index = (
        (local_relative
         + local_relative
         // math.lcm(current_threshold_m, current_threshold_n))
        % current_threshold_n
        + relative_block % threshold_m_dim_n
        // current_threshold_mn * threshold_block_num)
    if m_index >= block_dim_m or n_index >= block_dim_n:
        raise AssertionError("GroupedMatmul diagonal tile index is invalid")
    return m_index, n_index


@runtime_lru_cache(maxsize=256)
def _cann_mn_block_order(
        block_dim_m: int, block_dim_n: int) -> Tuple[Tuple[int, int], ...]:
    """Return one immutable CANN diagonal order for a launch tile grid."""

    if block_dim_m <= 0 or block_dim_n <= 0:
        raise ValueError("GroupedMatmul block dimensions must be positive")
    return tuple(
        _cann_mn_block_index(relative_block, block_dim_m, block_dim_n)
        for relative_block in range(block_dim_m * block_dim_n))


@runtime_lru_cache(maxsize=256)
def _cann_expert_areas(m, n, bm, bn, workers):
    """Padded MN area assigned to each relative AIC for one expert."""
    areas = [0] * workers
    order = _cann_mn_block_order(math.ceil(m / bm), math.ceil(n / bn))
    for block, (i, j) in enumerate(order):
        areas[block % workers] += min(bm, m - i * bm) * min(bn, n - j * bn)
    return len(order), tuple(areas)


def _cann_peak_worker_operations(work, counts, k, n, bm, bn):
    # GMMProcess carries the ring offset through expert boundaries. Tile
    # dimensions are multiples of 16, so pre-aligning each expert's extent
    # gives exactly the same fragments as rounding each edge separately.
    workers = work.worker_count
    areas = [0] * workers
    offset = 0
    for rows in counts:
        if not rows:
            continue
        blocks, relative = _cann_expert_areas(
            math.ceil(rows / 16) * 16, math.ceil(n / 16) * 16, bm, bn, workers)
        for index, area in enumerate(relative):
            areas[(offset + index) % workers] += area
        offset = (offset + blocks) % workers
    if sum(areas) * 2 * k != work.tensor_operations:
        raise ValueError("CANN worker assignment does not conserve matrix work")
    return max(areas) * 2 * k


def _cann_grouped_matmul_work(kernel: KernelSpec) -> _CannGroupedMatmulWork:
    """Price version-bound BF16 launch tiles on their assigned AICs."""

    if kernel.launch.execution_variant != kernel.variant:
        raise ValueError(
            "CANN GroupedMatmul launch variant disagrees with the kernel")
    if kernel.launch.grid != (kernel.launch.grid_size, 1, 1):
        raise ValueError("CANN GroupedMatmul requires a one-dimensional grid")
    if kernel.launch.block != (1, 1, 1):
        raise ValueError("CANN GroupedMatmul requires one mixed task per block")
    worker_count = kernel.launch.grid_size
    _, _, projection_k, projection_n = _projection(kernel)
    tile_m, tile_n, tile_k = _tile(kernel)
    if tile_m % 16 or tile_n % 16 or tile_k % 16:
        raise ValueError("CANN GroupedMatmul BF16 tiles must be 16-aligned")
    global_counts, local_counts = _routing(kernel)
    if any(rows < 0 for rows in global_counts):
        raise ValueError("CANN GroupedMatmul global expert rows cannot be negative")
    if any(rows < 0 for rows in local_counts):
        raise ValueError("CANN GroupedMatmul expert rows cannot be negative")
    expected_global_rows = (
        int(kernel.shape["tokens"]) * int(kernel.shape["topk"]))
    if sum(global_counts) != expected_global_rows:
        raise ValueError(
            "CANN GroupedMatmul global routing must conserve tokens*topk")
    if any(local > global_ for local, global_ in zip(
            local_counts, global_counts)):
        raise ValueError(
            "CANN GroupedMatmul local expert rows cannot exceed global rows")
    routed_rows = sum(local_counts)
    expected_tile = (
        min(128, ((expected_global_rows + 15) // 16) * 16), 256, 64)
    if (tile_m, tile_n, tile_k) != expected_tile:
        raise ValueError(
            "CANN 8.5.1 BF16 GroupedMatmul requires exact base tile "
            f"{expected_tile}, got {(tile_m, tile_n, tile_k)}")
    validate_cann_grouped_matmul_k(projection_k)

    populated_m_tiles = 0
    n_tiles = math.ceil(projection_n / tile_n)
    if int(kernel.attributes["expert_parallel_size"]) == 1:
        if (global_counts != local_counts
                or sum(local_counts) != expected_global_rows):
            raise ValueError(
                "single-rank CANN GroupedMatmul routing must conserve "
                "tokens*topk in both global and local counts")
    padded_n_total = (
        (n_tiles - 1) * tile_n
        + math.ceil((projection_n - (n_tiles - 1) * tile_n) / 16) * 16)
    tensor_operations = 0
    for rows in local_counts:
        if rows == 0:
            continue
        block_dim_m = math.ceil(rows / tile_m)
        block_dim_n = math.ceil(projection_n / tile_n)
        if block_dim_n != n_tiles:
            raise AssertionError(
                "CANN GroupedMatmul N-tile count changed across experts")
        populated_m_tiles += block_dim_m
        tail_rows = rows - (block_dim_m - 1) * tile_m
        padded_m_total = (
            (block_dim_m - 1) * tile_m
            + math.ceil(tail_rows / 16) * 16)
        tensor_operations += 2 * padded_m_total * padded_n_total * projection_k
    if tensor_operations <= 0:
        raise ValueError("CANN GroupedMatmul routing produced no Tensor work")
    return _CannGroupedMatmulWork(
        tensor_operations=tensor_operations,
        worker_count=worker_count,
        expert_group_count=len(local_counts),
        routed_rows=sum(local_counts),
        populated_m_tiles=populated_m_tiles,
        n_tiles=n_tiles,
    )


def _cann_grouped_operand_residency(
        kernel: KernelSpec, work: _CannGroupedMatmulWork,
        hardware) -> _CannGroupedOperandResidency:
    """Classify A/B tile requests using source order and physical L2 size."""

    if hardware.l2_size_bytes <= 0:
        raise ValueError(
            "CANN GroupedMatmul residency requires positive L2 capacity")
    _, _, projection_k, projection_n = _projection(kernel)
    tile_m, tile_n, tile_k = _tile(kernel)
    element_bytes = int(kernel.shape["dtype_bytes"])
    _, local_counts = _routing(kernel)
    result = simulate_cann_grouped_moe_operands(
        projection_k,
        projection_n,
        tile_m,
        tile_n,
        tile_k,
        element_bytes,
        work.worker_count,
        hardware.l2_size_bytes,
        local_counts,
        # CANN 8.5.1 GMMCompute::SetGlobalBufferW sets CACHE_MODE_DISABLE
        # on the local weight view when this expert has blockDimM == 1.
        bypass_single_m_expert_weights=(
            kernel.launch.algorithm == f"cann_grouped_matmul_{kernel.variant}"
            and kernel.dtype == "bf16"),
    )
    worker_fields = (
        "a_hits_by_worker",
        "a_misses_by_worker",
        "b_hits_by_worker",
        "b_misses_by_worker",
        "pair_hit_hit_by_worker",
        "pair_hit_miss_by_worker",
        "pair_miss_hit_by_worker",
        "pair_miss_miss_by_worker",
    )
    for field_name in worker_fields:
        values = result[field_name]
        if len(values) != work.worker_count:
            raise ValueError(
                "CANN GroupedMatmul residency worker count disagrees with "
                "the launch")
        if any(value < 0 for value in values):
            raise ValueError(
                "CANN GroupedMatmul residency counts cannot be negative")
    tile_classes_by_worker = result["tile_classes_by_worker"]
    if len(tile_classes_by_worker) != work.worker_count:
        raise ValueError(
            "CANN GroupedMatmul tile census worker count disagrees with "
            "the launch")
    if any(
            any(logical_m <= 0 or logical_n <= 0 or count <= 0
                for logical_m, logical_n, count in worker_classes)
            for worker_classes in tile_classes_by_worker):
        raise ValueError("CANN GroupedMatmul tile census is invalid")
    if result["l2_read_bytes"] <= 0 or result["dram_read_bytes"] <= 0:
        raise ValueError(
            "CANN GroupedMatmul residency must produce positive traffic")
    if result["dram_read_bytes"] > result["l2_read_bytes"]:
        raise ValueError(
            "CANN GroupedMatmul DRAM reads cannot exceed L2 ingress reads")
    return _CannGroupedOperandResidency(
        a_hits_by_worker=result["a_hits_by_worker"],
        a_misses_by_worker=result["a_misses_by_worker"],
        b_hits_by_worker=result["b_hits_by_worker"],
        b_misses_by_worker=result["b_misses_by_worker"],
        pair_hit_hit_by_worker=result["pair_hit_hit_by_worker"],
        pair_hit_miss_by_worker=result["pair_hit_miss_by_worker"],
        pair_miss_hit_by_worker=result["pair_miss_hit_by_worker"],
        pair_miss_miss_by_worker=result["pair_miss_miss_by_worker"],
        tile_classes_by_worker=tile_classes_by_worker,
        l2_read_bytes=result["l2_read_bytes"],
        dram_read_bytes=result["dram_read_bytes"],
    )


def _cann_grouped_operand_hit_fractions(
        kernel: KernelSpec,
        residency: _CannGroupedOperandResidency) -> Tuple[float, float]:
    """Recover exact full-stream A/B hit fractions when tiles are complete.

    The native source-order replay includes M/N tails in its aggregate L2 and
    DRAM byte totals, while its legacy per-worker counters intentionally cover
    only full descriptors.  When K and N are both exact tile multiples, every
    B request is represented by those counters.  Subtracting its exact bytes
    from the aggregate totals therefore recovers the complete A stream,
    including M tails, without adding an execution-order assumption.
    """

    _, _, projection_k, projection_n = _projection(kernel)
    _, tile_n, tile_k = _tile(kernel)
    a_total = sum(residency.a_hits_by_worker) + sum(
        residency.a_misses_by_worker)
    b_total = sum(residency.b_hits_by_worker) + sum(
        residency.b_misses_by_worker)
    a_hit_fraction = (
        sum(residency.a_hits_by_worker) / a_total if a_total else 0.0)
    b_hit_fraction = (
        sum(residency.b_hits_by_worker) / b_total if b_total else 0.0)
    if projection_k % tile_k or projection_n % tile_n:
        return a_hit_fraction, b_hit_fraction

    element_bytes = int(kernel.shape["dtype_bytes"])
    b_descriptor_bytes = tile_n * tile_k * element_bytes
    b_l2_read_bytes = b_total * b_descriptor_bytes
    b_dram_read_bytes = (
        sum(residency.b_misses_by_worker) * b_descriptor_bytes)
    a_l2_read_bytes = residency.l2_read_bytes - b_l2_read_bytes
    a_dram_read_bytes = residency.dram_read_bytes - b_dram_read_bytes
    if (a_l2_read_bytes <= 0 or a_dram_read_bytes < 0
            or a_dram_read_bytes > a_l2_read_bytes):
        raise AssertionError(
            "CANN GroupedMatmul source-order operand bytes are inconsistent")
    a_hit_fraction = 1.0 - a_dram_read_bytes / a_l2_read_bytes
    return a_hit_fraction, b_hit_fraction


def _gpu_operand_element_bytes(kernel: KernelSpec) -> int:
    """Return the A/B operand element width of the grouped GEMM.

    Pinned vLLM 0.11.0 ``fused_experts_impl`` quantizes the W1 input and the
    W2 input with ``moe_kernel_quantize_input`` before invoking the
    ``use_fp8_w8a8`` Triton kernel, so an FP8 routed-expert GEMM loads one-byte
    activations and one-byte weights; its output cache stays in the BF16
    compute dtype.  BF16 routed experts, and legacy specs that declare no
    routed quantization contract, load operands in the activation dtype.
    INT4 routed experts use the separate Marlin model.
    """

    activation_bytes = int(kernel.shape["dtype_bytes"])
    if "routed_weight_dtype" not in kernel.attributes:
        return activation_bytes
    routed_weight_dtype = kernel.attributes["routed_weight_dtype"]
    if routed_weight_dtype == "bf16":
        return activation_bytes
    if routed_weight_dtype == "fp8":
        return 1
    raise ValueError(
        "GPU grouped FUSED_MOE operand width requires bf16 or fp8 routed "
        f"weights, got {routed_weight_dtype!r}")


def _gpu_operand_replay_factors(kernel: KernelSpec) -> Tuple[int, int]:
    """Return launch-bound L2-ingress stream multiplicities.

    A value of one is the source-issued base stream.  MetaX BM64's value of
    two is a version-bound, same-invocation non-duration counter observation;
    it is not a cross-tile replay law.  In particular, BM16 contains counter
    outliers that prevent interpreting its value of one as a complete model
    of all physical L2 traffic.  The missing mechanism remains explicit in
    diagnostics instead of being inferred from production duration.
    """

    a_value = kernel.launch.parameters["operand_replay_a"]
    b_value = kernel.launch.parameters["operand_replay_b"]
    if (not float(a_value).is_integer()
            or not float(b_value).is_integer()):
        raise ValueError("FUSED_MOE operand replay counts must be integers")
    a_replay, b_replay = int(a_value), int(b_value)
    if a_replay <= 0 or b_replay <= 0:
        raise ValueError("FUSED_MOE operand replay counts must be positive")
    return a_replay, b_replay


def _gpu_group_size(kernel):
    raw_group_size = kernel.launch.parameters["group_size_m"]
    if (isinstance(raw_group_size, bool)
            or not isinstance(raw_group_size, (int, float))
            or not float(raw_group_size).is_integer()
            or raw_group_size <= 0):
        raise ValueError(
            "grouped FUSED_MOE group_size_m must be a positive integer")
    return int(raw_group_size)


def _gpu_grouped_operand_signature(
        kernel: KernelSpec, active_rows=None) -> MemoryAccessClassSignature:
    """Return the exact tile signature for the combined A+B read stream."""

    tile_m, tile_n, tile_k = _tile(kernel)
    if active_rows is None:
        active_rows = tile_m
    if (isinstance(active_rows, bool)
            or not isinstance(active_rows, int)
            or active_rows <= 0 or active_rows > tile_m):
        raise ValueError(
            "grouped FUSED_MOE active rows must be within the M tile")
    group_size = _gpu_group_size(kernel)
    # The signature keys a measured tile service class.  Every published
    # grouped-operand service was measured on BF16 tiles, so an FP8 operand
    # stream reuses its BF16 tile class as a declared proxy; the bytes it
    # moves are counted at the true operand width in the traffic model.
    element_bytes = int(kernel.shape["dtype_bytes"])
    return MemoryAccessClassSignature(
        access_class=_GROUPED_OPERAND_SERVICE,
        dtype=kernel.dtype,
        tile_m=tile_m,
        tile_k=tile_k,
        logical_row_bytes=(
            active_rows * tile_k + tile_k * tile_n) * element_bytes,
        operand_role="combined",
        tile_n=tile_n,
        group_size_m=group_size,
    )


def _gpu_exact_grouped_operand_service(kernel: KernelSpec, hardware):
    """Return the exact combined service, without cross-tile fallback."""

    signature = _gpu_grouped_operand_signature(kernel)
    matches = tuple(
        service for service in hardware.memory_access_class_services
        if service.service == _GROUPED_OPERAND_SERVICE
        and service.access_kind == "read"
        and service.ingress_resource_role == "l2_cache"
        and service.signature == signature)
    if len(matches) > 1:
        raise ValueError(
            "grouped FUSED_MOE repeats an exact combined operand service")
    return matches[0] if matches else None


def _native_memory_service_catalog(hardware):
    """Index only plain native records for one synchronous selector call."""
    from types import GetSetDescriptorType
    hw_fields, service_fields = vars(HWSpec), vars(MemoryAccessClassService)
    if (type(hardware) is not HWSpec
            or HWSpec.__getattribute__ is not object.__getattribute__
            or MemoryAccessClassService.__getattribute__ is not object.__getattribute__
            or "memory_access_class_services" in hw_fields or "service" in service_fields
            or "__dict__" not in hw_fields or "__dict__" not in service_fields
            or type(hw_fields["__dict__"]) is not GetSetDescriptorType
            or type(service_fields["__dict__"]) is not GetSetDescriptorType
            or hw_fields["__dict__"].__objclass__ is not HWSpec
            or service_fields["__dict__"].__objclass__ is not MemoryAccessClassService
            or type(_NVIDIA_E128_H2048_8250_ACTIVE_8318_MAX_SERVICE_BY_VARIANT) is not dict
            or type(_NVIDIA_E8_H4096_EXACT_W2_SERVICE_BY_TOPOLOGY) is not dict):
        return None
    namespace = vars(hardware)
    if ("memory_access_class_services" not in namespace
            or type(namespace["memory_access_class_services"]) is not tuple):
        return None
    table = namespace["memory_access_class_services"]
    if any(type(record) is not MemoryAccessClassService
            or "service" not in vars(record) or type(vars(record)["service"]) is not str
            for record in table):
        return None
    groups = {}
    for record in table:
        if record.service not in groups:
            groups[record.service] = []
        groups[record.service].append(record)
    catalog = {name: tuple(records) for name, records in groups.items()}
    return namespace, table, catalog, frozenset(catalog)


class _MissingExpertService(ValueError):
    """A selected operand or instruction program lacks its measured service."""


def _nvidia_source_depth_operand_service(kernel: KernelSpec, hardware, *, require_exact=False):
    """Select full-source services for statically bounded launch depths."""

    # All indexed reads precede metadata callbacks. The final post-metadata
    # query below deliberately retains its live ordinary scan.
    catalog = _native_memory_service_catalog(hardware)

    def _services_for(name):
        nonlocal catalog
        if (catalog is not None and type(name) is str
                and "memory_access_class_services" in catalog[0]
                and catalog[0]["memory_access_class_services"] is catalog[1]):
            return catalog[2][name] if name in catalog[2] else ()
        catalog = None
        return tuple(service for service in hardware.memory_access_class_services
            if service.service == name)

    def _declared_names(names):
        nonlocal catalog
        if (catalog is not None and type(names) in (tuple, set, frozenset)
                and all(type(name) is str for name in names)
                and "memory_access_class_services" in catalog[0]
                and catalog[0]["memory_access_class_services"] is catalog[1]):
            return set(catalog[3].intersection(names))
        catalog = None
        return {service.service for service in hardware.memory_access_class_services
            if service.service in names}

    service_names = (
        _NVIDIA_EIGHT_EXPERT_68_ACTIVE_72_MAX_W1_SERVICE,
        _NVIDIA_EIGHT_EXPERT_132_ACTIVE_136_MAX_W1_SERVICE,
    )
    declared_w1_names = _declared_names(service_names)
    if declared_w1_names and declared_w1_names != set(service_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE source-depth service family must be "
            "complete")
    deep_w2_services = _services_for(_NVIDIA_E512_DEEP_W2_SERVICE)
    if len(deep_w2_services) > 1:
        raise ValueError(
            "NVIDIA grouped FUSED_MOE repeats its deep W2 source service")
    e128_deep_w2_services = _services_for(_NVIDIA_E128_DEEP_W2_SERVICE)
    if len(e128_deep_w2_services) > 1:
        raise ValueError(
            "NVIDIA grouped FUSED_MOE repeats its E128 deep W2 source service")
    e128_h4096_deep_w1_services = _services_for(_NVIDIA_E128_H4096_4156_ACTIVE_4222_MAX_W1_SERVICE)
    if len(e128_h4096_deep_w1_services) > 1:
        raise ValueError(
            "NVIDIA grouped FUSED_MOE repeats its E128 H4096 4156/4222 "
            "W1 source service")
    e128_h2048_names = set(
        _NVIDIA_E128_H2048_8250_ACTIVE_8318_MAX_SERVICE_BY_VARIANT.values())
    declared_e128_h2048_names = _declared_names(e128_h2048_names)
    if (declared_e128_h2048_names
            and declared_e128_h2048_names != e128_h2048_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE E128 H2048 exact source service "
            "family must be complete")
    e8_h6144_deep_w2_services = _services_for(_NVIDIA_E8_H6144_DEEP_W2_SERVICE)
    if len(e8_h6144_deep_w2_services) > 1:
        raise ValueError(
            "NVIDIA grouped FUSED_MOE repeats its E8 H6144 deep W2 "
            "source service")
    e8_h6144_260_active_264_w2_services = _services_for(_NVIDIA_E8_H6144_260_ACTIVE_264_MAX_W2_SERVICE)
    if len(e8_h6144_260_active_264_w2_services) > 1:
        raise ValueError(
            "NVIDIA grouped FUSED_MOE repeats its E8 H6144 260/264 W2 "
            "source service")
    e8_h6144_deep_w1_services = _services_for(_NVIDIA_E8_H6144_DEEP_W1_SERVICE)
    if len(e8_h6144_deep_w1_services) > 1:
        raise ValueError(
            "NVIDIA grouped FUSED_MOE repeats its E8 H6144 deep W1 "
            "source service")
    e8_h4096_exact_w2_names = set(
        _NVIDIA_E8_H4096_EXACT_W2_SERVICE_BY_TOPOLOGY.values())
    declared_e8_h4096_exact_w2_names = _declared_names(e8_h4096_exact_w2_names)
    if (declared_e8_h4096_exact_w2_names
            and declared_e8_h4096_exact_w2_names
            != e8_h4096_exact_w2_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE E8 H4096 exact W2 source service "
            "family must be complete")
    e512_h4096_deep_w1_services = _services_for(_NVIDIA_E512_H4096_DEEP_W1_SERVICE)
    if len(e512_h4096_deep_w1_services) > 1:
        raise ValueError(
            "NVIDIA grouped FUSED_MOE repeats its E512 H4096 deep W1 "
            "source service")
    e256_h7168_names = {
        _NVIDIA_E256_H7168_DEEP_W1_SERVICE,
        _NVIDIA_E256_H7168_DEEP_W2_SERVICE,
    }
    declared_e256_h7168_names = _declared_names(e256_h7168_names)
    if (declared_e256_h7168_names
            and declared_e256_h7168_names != e256_h7168_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE E256 H7168 source-depth service "
            "family must be complete")
    e256_h7168_mid_workspace_names = {
        _NVIDIA_E256_H7168_MID_WORKSPACE_W1_SERVICE,
        _NVIDIA_E256_H7168_MID_WORKSPACE_W2_SERVICE,
    }
    declared_e256_h7168_mid_workspace_names = _declared_names(e256_h7168_mid_workspace_names)
    if (declared_e256_h7168_mid_workspace_names
            and declared_e256_h7168_mid_workspace_names
            != e256_h7168_mid_workspace_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE E256 H7168 mid-workspace source "
            "service family must be complete")
    e256_h7168_2166_w2_services = _services_for(_NVIDIA_E256_H7168_2166_ACTIVE_2300_MAX_W2_SERVICE)
    if len(e256_h7168_2166_w2_services) > 1:
        raise ValueError(
            "NVIDIA grouped FUSED_MOE repeats its E256 H7168 2166/2300 "
            "W2 source service")
    e256_h7168_2166_w1_services = _services_for(_NVIDIA_E256_H7168_2166_EXACT_W1_SERVICE)
    if len(e256_h7168_2166_w1_services) > 1:
        raise ValueError(
            "NVIDIA grouped FUSED_MOE repeats its E256 H7168 2166/2300 "
            "W1 source service")
    e8_h6144_short_names = {
        _NVIDIA_E8_H6144_8_ACTIVE_9_MAX_W1_SERVICE,
        _NVIDIA_E8_H6144_8_ACTIVE_9_MAX_W2_SERVICE,
    }
    declared_e8_h6144_short_names = _declared_names(e8_h6144_short_names)
    if (declared_e8_h6144_short_names
            and declared_e8_h6144_short_names != e8_h6144_short_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE E8 H6144 8/9 source service family "
            "must be complete")
    deep_h2880_services = _services_for(_NVIDIA_DEEP_H2880_W1_W2_SERVICE)
    if len(deep_h2880_services) > 1:
        raise ValueError(
            "NVIDIA grouped FUSED_MOE repeats its deep H2880 source service")
    e32_h2880_short_names = {
        _NVIDIA_E32_H2880_32_ACTIVE_36_MAX_W1_SERVICE,
        _NVIDIA_E32_H2880_32_ACTIVE_36_MAX_W2_SERVICE,
    }
    declared_e32_h2880_short_names = _declared_names(e32_h2880_short_names)
    if (declared_e32_h2880_short_names
            and declared_e32_h2880_short_names != e32_h2880_short_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE E32 H2880 short source-depth service "
            "family must be complete")
    e32_h2880_names = {
        _NVIDIA_E32_H2880_143_ACTIVE_160_MAX_W1_SERVICE,
        _NVIDIA_E32_H2880_143_ACTIVE_160_MAX_W2_SERVICE,
    }
    declared_e32_h2880_names = _declared_names(e32_h2880_names)
    if (declared_e32_h2880_names
            and declared_e32_h2880_names != e32_h2880_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE E32 H2880 source-depth service "
            "family must be complete")
    e512_mid_depth_names = {
        _NVIDIA_E512_1001_ACTIVE_1144_MAX_W1_SERVICE,
        _NVIDIA_E512_1001_ACTIVE_1144_MAX_W2_SERVICE,
    }
    declared_e512_mid_depth_names = _declared_names(e512_mid_depth_names)
    if (declared_e512_mid_depth_names
            and declared_e512_mid_depth_names != e512_mid_depth_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE E512 source-depth service family "
            "must be complete")
    e128_bm64_names = {
        _NVIDIA_BM64_E128_574_ACTIVE_638_MAX_W1_SERVICE,
        _NVIDIA_BM64_E128_574_ACTIVE_638_MAX_W2_SERVICE,
    }
    declared_e128_bm64_names = _declared_names(e128_bm64_names)
    if (declared_e128_bm64_names
            and declared_e128_bm64_names != e128_bm64_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE BM64 E128 source-depth service "
            "family must be complete")
    e128_h2880_1084_names = {
        _NVIDIA_E128_H2880_1084_ACTIVE_1150_EXACT_W1_SERVICE,
        _NVIDIA_E128_H2880_1084_ACTIVE_1150_EXACT_W2_SERVICE,
    }
    declared_e128_h2880_1084_names = _declared_names(e128_h2880_1084_names)
    if (declared_e128_h2880_1084_names
            and declared_e128_h2880_1084_names != e128_h2880_1084_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE E128 H2880 exact source service "
            "family must be complete")
    bm16_h2880_names = {
        _NVIDIA_BM16_H2880_31_ACTIVE_SERVICE,
        _NVIDIA_BM16_H2880_53_ACTIVE_SERVICE,
    }
    declared_bm16_h2880_names = _declared_names(bm16_h2880_names)
    if (declared_bm16_h2880_names
            and declared_bm16_h2880_names != bm16_h2880_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE BM16 H2880 source-depth service "
            "family must be complete")
    sparse_w2_names = {
        _NVIDIA_BM16_E256_16_ACTIVE_241_MAX_W2_SERVICE,
        _NVIDIA_BM16_E512_20_ACTIVE_482_MAX_W2_SERVICE,
    }
    declared_sparse_w2_names = _declared_names(sparse_w2_names)
    if (declared_sparse_w2_names
            and declared_sparse_w2_names != sparse_w2_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE sparse W2 source-depth service "
            "family must be complete")
    e128_shallow_names = {
        _NVIDIA_BM16_E128_88_ACTIVE_128_MAX_W1_SERVICE,
        _NVIDIA_BM16_E128_88_ACTIVE_128_MAX_W2_SERVICE,
    }
    declared_e128_shallow_names = _declared_names(e128_shallow_names)
    if (declared_e128_shallow_names
            and declared_e128_shallow_names != e128_shallow_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE shallow E128 source-depth service "
            "family must be complete")
    e128_mid_depth_names = {
        _NVIDIA_BM16_E128_177_ACTIVE_248_MAX_W1_SERVICE,
        _NVIDIA_BM16_E128_177_ACTIVE_248_MAX_W2_SERVICE,
    }
    declared_e128_mid_depth_names = _declared_names(e128_mid_depth_names)
    if (declared_e128_mid_depth_names
            and declared_e128_mid_depth_names != e128_mid_depth_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE mid-depth E128 source service "
            "family must be complete")
    e8_shallow_names = {
        _NVIDIA_BM16_E8_7_ACTIVE_8_MAX_W1_SERVICE,
        _NVIDIA_BM16_E8_7_ACTIVE_8_MAX_W2_SERVICE,
    }
    declared_e8_shallow_names = _declared_names(e8_shallow_names)
    if (declared_e8_shallow_names
            and declared_e8_shallow_names != e8_shallow_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE shallow E8 source service family "
            "must be complete")
    e8_h6144_names = {
        _NVIDIA_BM16_E8_H6144_7_ACTIVE_8_MAX_W1_SERVICE,
        _NVIDIA_BM16_E8_H6144_7_ACTIVE_8_MAX_W2_SERVICE,
    }
    declared_e8_h6144_names = _declared_names(e8_h6144_names)
    if (declared_e8_h6144_names
            and declared_e8_h6144_names != e8_h6144_names):
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE H6144 E8 source service family "
            "must be complete")
    if (not require_exact and not declared_w1_names and not deep_w2_services
            and not e128_deep_w2_services
            and not e128_h4096_deep_w1_services
            and not declared_e128_h2048_names
            and not e8_h6144_deep_w2_services
            and not e8_h6144_260_active_264_w2_services
            and not e8_h6144_deep_w1_services
            and not declared_e8_h4096_exact_w2_names
            and not e512_h4096_deep_w1_services
            and not declared_e256_h7168_names
            and not declared_e256_h7168_mid_workspace_names
            and not e256_h7168_2166_w2_services
            and not declared_e8_h6144_short_names
            and not deep_h2880_services
            and not declared_e32_h2880_short_names
            and not declared_e32_h2880_names
            and not declared_e512_mid_depth_names
            and not declared_e128_bm64_names
            and not declared_e128_h2880_1084_names
            and not declared_bm16_h2880_names
            and not declared_sparse_w2_names
            and not declared_e128_shallow_names
            and not declared_e128_mid_depth_names
            and not declared_e8_shallow_names
            and not declared_e8_h6144_names):
        return None
    tile_m, tile_n, tile_k = _tile(kernel)
    raw_group_size = kernel.launch.parameters["group_size_m"]
    variant, source_rows, projection_k, projection_n = _projection(kernel)
    e32_n_tiles_by_variant = {"w1": 90, "w2": 45}
    e512_service_by_variant = {
        "w1": _NVIDIA_E512_1001_ACTIVE_1144_MAX_W1_SERVICE,
        "w2": _NVIDIA_E512_1001_ACTIVE_1144_MAX_W2_SERVICE,
    }
    experts = int(kernel.shape["experts"])
    _, local_counts = _routing(kernel)
    n_tiles = math.ceil(projection_n / tile_n)
    if kernel.launch.grid_size % n_tiles:
        raise ValueError(
            "NVIDIA grouped FUSED_MOE grid must contain whole M-tile rows")
    m_tile_census = tuple(
        math.ceil(rows / tile_m) if rows > 0 else 0
        for rows in local_counts)
    topology = (
        sum(m_tile_census),
        kernel.launch.grid_size // n_tiles,
    )
    routed_rows = sum(local_counts)
    if kernel.dtype != "bf16":
        return None
    if ((tile_m, tile_n, tile_k, raw_group_size) == (16, 32, 64, 1.0)
            and (require_exact or declared_e8_h6144_names)
            and experts == 8
            and topology == (7, 8)
            and (
                (variant == "w1"
                 and (math.ceil(projection_k / tile_k), n_tiles)
                 == (96, 1024))
                or (variant == "w2"
                    and (math.ceil(projection_k / tile_k), n_tiles)
                    == (256, 192)))):
        service_name = {
            "w1": _NVIDIA_BM16_E8_H6144_7_ACTIVE_8_MAX_W1_SERVICE,
            "w2": _NVIDIA_BM16_E8_H6144_7_ACTIVE_8_MAX_W2_SERVICE,
        }[variant]
    elif ((tile_m, tile_n, tile_k, raw_group_size) == (16, 32, 64, 1.0)
            and (require_exact or declared_e8_shallow_names)
            and experts == 8
            and topology == (7, 8)
            and (
                (variant == "w1"
                 and (math.ceil(projection_k / tile_k), n_tiles)
                 == (64, 896))
                or (variant == "w2"
                    and (math.ceil(projection_k / tile_k), n_tiles)
                    == (224, 128)))):
        service_name = {
            "w1": _NVIDIA_BM16_E8_7_ACTIVE_8_MAX_W1_SERVICE,
            "w2": _NVIDIA_BM16_E8_7_ACTIVE_8_MAX_W2_SERVICE,
        }[variant]
    elif ((tile_m, tile_n, tile_k, raw_group_size) == (16, 32, 64, 1.0)
            and (require_exact or declared_e128_mid_depth_names)
            and experts == 128
            and topology == (177, 248)
            and (
                (variant == "w1"
                 and (math.ceil(projection_k / tile_k), n_tiles)
                 == (32, 48))
                or (variant == "w2"
                    and (math.ceil(projection_k / tile_k), n_tiles)
                    == (12, 64)))):
        service_name = {
            "w1": _NVIDIA_BM16_E128_177_ACTIVE_248_MAX_W1_SERVICE,
            "w2": _NVIDIA_BM16_E128_177_ACTIVE_248_MAX_W2_SERVICE,
        }[variant]
    elif ((tile_m, tile_n, tile_k, raw_group_size) == (16, 32, 64, 1.0)
            and (require_exact or declared_e128_shallow_names)
            and experts == 128
            and topology == (88, 128)
            and (
                (variant == "w1"
                 and (math.ceil(projection_k / tile_k), n_tiles)
                 == (64, 96))
                or (variant == "w2"
                    and (math.ceil(projection_k / tile_k), n_tiles)
                    == (24, 128)))):
        service_name = {
            "w1": _NVIDIA_BM16_E128_88_ACTIVE_128_MAX_W1_SERVICE,
            "w2": _NVIDIA_BM16_E128_88_ACTIVE_128_MAX_W2_SERVICE,
        }[variant]
    elif ((tile_m, tile_n, tile_k, raw_group_size) == (16, 32, 64, 1.0)
            and (require_exact or declared_sparse_w2_names)
            and variant == "w2"
            and (math.ceil(projection_k / tile_k), n_tiles) == (8, 64)
            and (experts, topology) in {
                (256, (16, 241)),
                (512, (20, 482)),
            }):
        service_name = {
            (256, (16, 241)):
                _NVIDIA_BM16_E256_16_ACTIVE_241_MAX_W2_SERVICE,
            (512, (20, 482)):
                _NVIDIA_BM16_E512_20_ACTIVE_482_MAX_W2_SERVICE,
        }[(experts, topology)]
    elif ((tile_m, tile_n, tile_k, raw_group_size) == (16, 32, 64, 1.0)
            and (require_exact or declared_bm16_h2880_names)
            and experts == 128
            and math.ceil(projection_k / tile_k) == 45
            and (
                (variant == "w1" and n_tiles == 180)
                or (variant == "w2" and n_tiles == 90))):
        if ((variant == "w1" and topology == (31, 32))
                or (variant == "w2" and topology == (31, 122))):
            service_name = _NVIDIA_BM16_H2880_31_ACTIVE_SERVICE
        elif topology == (53, 124):
            service_name = _NVIDIA_BM16_H2880_53_ACTIVE_SERVICE
        else:
            return None
    elif ((tile_m, tile_n, tile_k, raw_group_size)
            != (64, 64, 32, 8.0)):
        return None
    elif ((require_exact or declared_e128_bm64_names)
            and experts == 128
            and topology == (574, 638)
            and (
                (variant == "w1"
                 and (math.ceil(projection_k / tile_k), n_tiles)
                 == (64, 24))
                or (variant == "w2"
                    and (math.ceil(projection_k / tile_k), n_tiles)
                    == (24, 32)))):
        service_name = {
            "w1": _NVIDIA_BM64_E128_574_ACTIVE_638_MAX_W1_SERVICE,
            "w2": _NVIDIA_BM64_E128_574_ACTIVE_638_MAX_W2_SERVICE,
        }[variant]
    elif ((require_exact or declared_e32_h2880_short_names)
            and experts == 32
            and math.ceil(projection_k / tile_k) == 90
            and variant in ("w1", "w2")
            and n_tiles == e32_n_tiles_by_variant[variant]
            and topology == (32, 36)):
        service_by_topology = {
            (32, 36): {
                "w1": _NVIDIA_E32_H2880_32_ACTIVE_36_MAX_W1_SERVICE,
                "w2": _NVIDIA_E32_H2880_32_ACTIVE_36_MAX_W2_SERVICE,
            },
        }
        service_name = service_by_topology[topology][variant]
    elif ((require_exact or declared_e32_h2880_names)
            and experts == 32
            and math.ceil(projection_k / tile_k) == 90
            and variant in ("w1", "w2")
            and n_tiles == e32_n_tiles_by_variant[variant]
            and topology == (143, 160)):
        service_by_topology = {
            (143, 160): {
                "w1": _NVIDIA_E32_H2880_143_ACTIVE_160_MAX_W1_SERVICE,
                "w2": _NVIDIA_E32_H2880_143_ACTIVE_160_MAX_W2_SERVICE,
            },
        }
        service_name = service_by_topology[topology][variant]
    elif ((require_exact or declared_e512_mid_depth_names)
            and experts == 512
            and topology == (1001, 1144)
            and (
                (variant == "w1"
                 and (math.ceil(projection_k / tile_k), n_tiles)
                 == (128, 32))
                or (variant == "w2"
                    and (math.ceil(projection_k / tile_k), n_tiles)
                    == (32, 64)))):
        service_name = e512_service_by_variant[variant]
    elif ((require_exact or declared_e128_h2880_1084_names)
            and experts == 128
            and topology == (1084, 1150)
            and m_tile_census
            == _NVIDIA_E128_H2880_1084_ACTIVE_1150_M_TILE_CENSUS
            and (
                (variant == "w1"
                 and (math.ceil(projection_k / tile_k), n_tiles)
                 == (90, 90))
                or (variant == "w2"
                    and (math.ceil(projection_k / tile_k), n_tiles)
                    == (90, 45)))):
        service_name = {
            "w1": _NVIDIA_E128_H2880_1084_ACTIVE_1150_EXACT_W1_SERVICE,
            "w2": _NVIDIA_E128_H2880_1084_ACTIVE_1150_EXACT_W2_SERVICE,
        }[variant]
    elif ((require_exact or deep_h2880_services)
            and experts in (32, 128)
            and math.ceil(projection_k / tile_k) in (89, 90, 91)
            and (
                (variant == "w1" and n_tiles in (89, 90, 91))
                or (variant == "w2" and n_tiles in (44, 45, 46)))
            and topology[1] > (
                2 * hardware.num_compute_units * int(raw_group_size))):
        service_name = _NVIDIA_DEEP_H2880_W1_W2_SERVICE
    elif ((require_exact or deep_w2_services)
            and variant == "w2"
            and experts == 512
            and (math.ceil(projection_k / tile_k), n_tiles) == (32, 64)
            and topology[1] > (
                2 * hardware.num_compute_units * int(raw_group_size))):
        service_name = _NVIDIA_E512_DEEP_W2_SERVICE
    elif ((require_exact or e128_deep_w2_services)
            and variant == "w2"
            and experts == 128
            and (math.ceil(projection_k / tile_k), n_tiles) == (48, 64)
            and topology[1] > (
                2 * hardware.num_compute_units * int(raw_group_size))):
        service_name = _NVIDIA_E128_DEEP_W2_SERVICE
    elif ((require_exact or e128_h4096_deep_w1_services)
            and variant == "w1"
            and experts == 128
            and source_rows == 32768
            and int(kernel.shape["topk"]) == 8
            and (math.ceil(projection_k / tile_k), n_tiles) == (128, 48)
            and topology == (4156, 4222)
            and m_tile_census
            == _NVIDIA_E128_H4096_4156_ACTIVE_4222_MAX_W1_M_TILE_CENSUS):
        service_name = _NVIDIA_E128_H4096_4156_ACTIVE_4222_MAX_W1_SERVICE
    elif ((require_exact or declared_e128_h2048_names)
            and experts == 128
            and int(kernel.shape["topk"]) == 16
            and routed_rows == 524288
            and topology == (8250, 8318)
            and m_tile_census
            == _NVIDIA_E128_H2048_8250_ACTIVE_8318_MAX_M_TILE_CENSUS
            and (
                (variant == "w1"
                 and source_rows == 32768
                 and (math.ceil(projection_k / tile_k), n_tiles) == (64, 24))
                or (variant == "w2"
                    and source_rows == routed_rows
                    and (math.ceil(projection_k / tile_k), n_tiles)
                    == (24, 32)))):
        service_name = (
            _NVIDIA_E128_H2048_8250_ACTIVE_8318_MAX_SERVICE_BY_VARIANT[
                variant])
    elif ((require_exact or declared_e8_h6144_short_names)
            and experts == 8
            and topology == (8, 9)
            and (
                (variant == "w1"
                 and (math.ceil(projection_k / tile_k), n_tiles)
                 == (192, 512))
                or (variant == "w2"
                    and (math.ceil(projection_k / tile_k), n_tiles)
                    == (512, 96)))):
        service_name = {
            "w1": _NVIDIA_E8_H6144_8_ACTIVE_9_MAX_W1_SERVICE,
            "w2": _NVIDIA_E8_H6144_8_ACTIVE_9_MAX_W2_SERVICE,
        }[variant]
    elif ((require_exact or e8_h6144_deep_w2_services)
            and variant == "w2"
            and experts == 8
            and (math.ceil(projection_k / tile_k), n_tiles) == (512, 96)
            and topology[1] in (520, 1032)):
        service_name = _NVIDIA_E8_H6144_DEEP_W2_SERVICE
    elif ((require_exact or e8_h6144_260_active_264_w2_services)
            and variant == "w2"
            and experts == 8
            and (math.ceil(projection_k / tile_k), n_tiles) == (512, 96)
            and topology == (260, 264)):
        service_name = _NVIDIA_E8_H6144_260_ACTIVE_264_MAX_W2_SERVICE
    elif ((require_exact or e8_h6144_deep_w1_services)
            and variant == "w1"
            and experts == 8
            and (math.ceil(projection_k / tile_k), n_tiles) == (192, 512)
            and topology == (1028, 1032)
            and m_tile_census == _NVIDIA_E8_H6144_DEEP_W1_M_TILE_CENSUS):
        service_name = _NVIDIA_E8_H6144_DEEP_W1_SERVICE
    elif ((require_exact or declared_e8_h4096_exact_w2_names)
            and variant == "w2"
            and experts == 8
            and (math.ceil(projection_k / tile_k), n_tiles) == (448, 64)
            and topology in _NVIDIA_E8_H4096_EXACT_W2_SERVICE_BY_TOPOLOGY
            and m_tile_census
            == _NVIDIA_E8_H4096_EXACT_W2_M_TILE_CENSUS_BY_TOPOLOGY[
                topology]):
        service_name = _NVIDIA_E8_H4096_EXACT_W2_SERVICE_BY_TOPOLOGY[
            topology]
    elif ((require_exact or e512_h4096_deep_w1_services)
            and variant == "w1"
            and experts == 512
            and source_rows == 32768
            and routed_rows == 327680
            and topology == (5368, 5624)
            and m_tile_census == _NVIDIA_E512_H4096_DEEP_W1_M_TILE_CENSUS
            and (math.ceil(projection_k / tile_k), n_tiles) == (128, 32)):
        service_name = _NVIDIA_E512_H4096_DEEP_W1_SERVICE
    elif ((require_exact or declared_e256_h7168_mid_workspace_names)
            and experts == 256
            and topology[1] == 1276
            and (
                (variant == "w1"
                 and (math.ceil(projection_k / tile_k), n_tiles)
                 == (224, 64))
                or (variant == "w2"
                    and (math.ceil(projection_k / tile_k), n_tiles)
                    == (64, 112)))):
        service_name = {
            "w1": _NVIDIA_E256_H7168_MID_WORKSPACE_W1_SERVICE,
            "w2": _NVIDIA_E256_H7168_MID_WORKSPACE_W2_SERVICE,
        }[variant]
    elif ((require_exact or e256_h7168_2166_w2_services)
            and variant == "w2"
            and experts == 256
            and routed_rows == source_rows == 131072
            and topology == (2166, 2300)
            and (math.ceil(projection_k / tile_k), n_tiles) == (64, 112)):
        service_name = _NVIDIA_E256_H7168_2166_ACTIVE_2300_MAX_W2_SERVICE
    elif ((require_exact or e256_h7168_2166_w1_services)
            and variant == "w1"
            and experts == 256
            and routed_rows == 131072
            and topology == (2166, 2300)
            and m_tile_census == _NVIDIA_E256_H7168_2166_W1_M_TILE_CENSUS
            and (math.ceil(projection_k / tile_k), n_tiles) == (224, 64)):
        service_name = _NVIDIA_E256_H7168_2166_EXACT_W1_SERVICE
    elif ((require_exact or declared_e256_h7168_names)
            and experts == 256
            and topology == (4230, 4348)
            and m_tile_census == _NVIDIA_E256_H7168_DEEP_M_TILE_CENSUS
            and (
                (variant == "w1"
                 and (math.ceil(projection_k / tile_k), n_tiles)
                 == (224, 64))
                or (variant == "w2"
                    and (math.ceil(projection_k / tile_k), n_tiles)
                    == (64, 112)))):
        service_name = {
            "w1": _NVIDIA_E256_H7168_DEEP_W1_SERVICE,
            "w2": _NVIDIA_E256_H7168_DEEP_W2_SERVICE,
        }[variant]
    elif ((require_exact or declared_w1_names)
            and variant == "w1"
            and experts == 8
            and (math.ceil(projection_k / tile_k), n_tiles) == (192, 512)
            and topology == (68, 72)):
        service_name = _NVIDIA_EIGHT_EXPERT_68_ACTIVE_72_MAX_W1_SERVICE
    elif ((require_exact or declared_w1_names)
            and variant == "w1"
            and experts == 8
            and (math.ceil(projection_k / tile_k), n_tiles) == (192, 512)
            and topology == (132, 136)):
        service_name = _NVIDIA_EIGHT_EXPERT_132_ACTIVE_136_MAX_W1_SERVICE
    else:
        return None
    signature = dataclasses.replace(
        _gpu_grouped_operand_signature(kernel), access_class=service_name)
    matches = tuple(
        service for service in hardware.memory_access_class_services
        if service.service == service_name
        and service.access_kind == "read"
        and service.ingress_resource_role == "l2_cache"
        and service.signature == signature)
    if len(matches) != 1:
        raise _MissingExpertService(
            "NVIDIA grouped FUSED_MOE source depth requires one exact "
            f"{service_name!r} signature")
    return matches[0]


def _metax_multi_tile_operand_pipeline_service(
        kernel: KernelSpec, hardware, *, require_exact=False):
    """Select C500's source-shaped expert operand-pipeline envelope.

    The BM16 source clamps its launch storage for fewer than one M tile of
    activation rows. The BM64 source keeps one expert's weight pointer live
    across consecutive M tiles. Synthetic-routing mechanism probes separate
    these source-shaped lifetimes and their long-K versus wide-N pipelines;
    no production duration or case identity participates in the selection.
    """

    service_names = frozenset((
        _METAX_GROUPED_OPERAND_LONG_K_SERVICE,
        _METAX_GROUPED_OPERAND_WIDE_N_SERVICE,
        _METAX_GLOBAL_DEEP_OPERAND_LONG_K_SERVICE,
        _METAX_GLOBAL_LARGE_OPERAND_WIDE_N_SERVICE,
        _METAX_LONG_LIFETIME_OPERAND_LONG_K_SERVICE,
        _METAX_LONG_LIFETIME_OPERAND_WIDE_N_SERVICE,
        _METAX_REPEATED_OPERAND_DEEP_K_SERVICE,
        _METAX_REPEATED_OPERAND_WIDE_N_SERVICE,
        _METAX_REPEATED_OPERAND_BALANCED_N_SERVICE,
        _METAX_REPEATED_OPERAND_MID_LONG_K_SERVICE,
        _METAX_REPEATED_OPERAND_MID_WIDE_N_SERVICE,
        _METAX_SINGLE_TILE_OPERAND_LONG_K_SERVICE,
        _METAX_SINGLE_TILE_OPERAND_WIDE_N_SERVICE,
        _METAX_EIGHT_EXPERT_EIGHT_ACTIVE_TWELVE_MAX_W2_SERVICE,
        _METAX_EIGHT_EXPERT_SINGLE_TILE_LARGE_W1_SERVICE,
        _METAX_EIGHT_EXPERT_SINGLE_TILE_LARGE_W2_SERVICE,
        _METAX_EIGHT_EXPERT_SMALL_SINGLE_TILE_W1_SERVICE,
        _METAX_EIGHT_EXPERT_SMALL_SINGLE_TILE_W2_SERVICE,
        _METAX_EIGHT_EXPERT_STEADY_WIDE_N_SERVICE,
        _METAX_EIGHT_EXPERT_STEADY_K192_N512_W1_SERVICE,
        _METAX_EIGHT_EXPERT_68_ACTIVE_72_MAX_W1_SERVICE,
        _METAX_EIGHT_EXPERT_68_ACTIVE_72_MAX_W2_SERVICE,
        _METAX_EIGHT_EXPERT_68_ACTIVE_72_MAX_K128_N448_W1_SERVICE,
        _METAX_EIGHT_EXPERT_68_ACTIVE_72_MAX_K448_N64_W2_SERVICE,
        _METAX_E32_32_ACTIVE_48_MAX_W1_SERVICE,
        _METAX_E32_32_ACTIVE_48_MAX_W2_SERVICE,
        _METAX_E32_47_ACTIVE_64_MAX_W1_SERVICE,
        _METAX_E32_47_ACTIVE_64_MAX_W2_SERVICE,
        _METAX_E32_78_ACTIVE_96_MAX_W1_SERVICE,
        _METAX_E32_78_ACTIVE_96_MAX_W2_SERVICE,
        _METAX_E32_143_ACTIVE_160_MAX_W1_SERVICE,
        _METAX_E32_143_ACTIVE_160_MAX_W2_SERVICE,
        _METAX_E256_LONG_LIFETIME_LONG_K_SERVICE,
        _METAX_E256_LONG_LIFETIME_WIDE_N_SERVICE,
        _METAX_E256_LONG_LIFETIME_MID_W1_SERVICE,
        _METAX_E256_LONG_LIFETIME_MID_W2_SERVICE,
        _METAX_E512_DENSE_TEN_TO_ELEVEN_TILE_W1_SERVICE,
        _METAX_E512_DENSE_TEN_TO_ELEVEN_TILE_W2_SERVICE,
        _METAX_E512_DENSE_LARGE_W2_SERVICE,
        _METAX_E512_1010_ACTIVE_1144_MAX_W2_SERVICE,
        _METAX_E128_LONG_LIFETIME_W1_SERVICE,
        _METAX_E128_LONG_LIFETIME_W2_SERVICE,
        _METAX_E128_DEEP_W2_SERVICE,
        _METAX_E128_EIGHT_TILE_W1_SERVICE,
        _METAX_E128_EIGHT_TILE_W2_SERVICE,
        _METAX_E128_TOPK16_EIGHT_TILE_W1_SERVICE,
        _METAX_E128_EIGHT_TILE_WIDE_N_W2_SERVICE,
        _METAX_EIGHT_EXPERT_TWELVE_TILE_W2_SERVICE,
        _METAX_EIGHT_EXPERT_TWELVE_TILE_DEEP_W2_SERVICE,
        _METAX_EIGHT_EXPERT_TWELVE_TILE_K128_N448_W1_SERVICE,
        _METAX_EIGHT_EXPERT_TWELVE_TILE_K192_N512_W1_SERVICE,
        _METAX_EIGHT_EXPERT_TWENTY_ONE_TILE_W1_SERVICE,
        _METAX_EIGHT_EXPERT_TWENTY_ONE_TILE_W2_SERVICE,
        _METAX_EIGHT_EXPERT_TWENTY_ACTIVE_TWENTY_FOUR_MAX_W1_SERVICE,
        _METAX_EIGHT_EXPERT_TWENTY_ACTIVE_TWENTY_FOUR_MAX_W2_SERVICE,
        _METAX_E128_SPARSE_TWO_TILE_W1_SERVICE,
        _METAX_E128_SPARSE_TWO_TILE_W2_SERVICE,
        _METAX_E128_188_ACTIVE_254_MAX_W1_SERVICE,
        _METAX_E128_188_ACTIVE_254_MAX_W2_SERVICE,
        _METAX_E128_SINGLE_TILE_W1_SERVICE,
        _METAX_E128_SINGLE_TILE_W2_SERVICE,
        _METAX_E128_SINGLE_TILE_MID_W1_SERVICE,
        _METAX_E128_SINGLE_TILE_MID_W2_SERVICE,
        _METAX_E128_SINGLE_TILE_LARGE_W1_SERVICE,
        _METAX_E128_SINGLE_TILE_LARGE_W2_SERVICE,
        _METAX_E128_UPPER_TWO_TILE_W1_SERVICE,
        _METAX_E128_UPPER_TWO_TILE_W2_SERVICE,
        _METAX_E128_TOPK8_128_ACTIVE_190_MAX_W1_SERVICE,
        _METAX_E128_TOPK16_128_ACTIVE_190_MAX_W1_SERVICE,
        _METAX_E128_128_ACTIVE_190_MAX_W2_SERVICE,
        _METAX_E128_REPEATED_SOURCE_TOPK8_W1_SERVICE,
        _METAX_E128_REPEATED_SOURCE_TOPK16_W1_SERVICE,
        _METAX_E128_REPEATED_K24_N32_W2_SERVICE,
        _METAX_E256_EIGHT_TILE_LONG_K_SERVICE,
        _METAX_E256_EIGHT_TILE_WIDE_N_SERVICE,
        _METAX_E256_EIGHT_TILE_MID_W1_SERVICE,
        _METAX_E256_EIGHT_TILE_MID_W2_SERVICE,
        _METAX_E256_FOUR_TILE_LONG_K_SERVICE,
        _METAX_E256_FOUR_TILE_WIDE_N_SERVICE,
        _METAX_E256_FOUR_TILE_MID_LONG_K_SERVICE,
        _METAX_E256_FOUR_TILE_MID_WIDE_N_SERVICE,
        _METAX_E128_FOUR_TILE_W1_SERVICE,
        _METAX_E128_FOUR_TILE_W2_SERVICE,
        _METAX_E128_FOUR_TILE_LARGE_W1_SERVICE,
        _METAX_E128_FOUR_TILE_LARGE_W2_SERVICE,
        _METAX_E256_UPPER_TWO_TILE_LONG_K_SERVICE,
        _METAX_E256_UPPER_TWO_TILE_WIDE_N_SERVICE,
        _METAX_E256_SINGLE_TILE_W1_SERVICE,
        _METAX_E256_SINGLE_TILE_W2_SERVICE,
        _METAX_E256_SINGLE_TILE_MID_DEEP_W1_SERVICE,
        _METAX_E256_SINGLE_TILE_MID_DEEP_W2_SERVICE,
        _METAX_E256_SINGLE_TILE_LARGE_W1_SERVICE,
        _METAX_E256_SINGLE_TILE_LARGE_W2_SERVICE,
        _METAX_E256_SINGLE_TILE_LARGE_DEEP_W1_SERVICE,
        _METAX_E256_SINGLE_TILE_LARGE_DEEP_W2_SERVICE,
        _METAX_E512_SINGLE_TILE_W1_SERVICE,
        _METAX_E512_SINGLE_TILE_W2_SERVICE,
        _METAX_BM16_E512_ALL_ACTIVE_SHORT_QUEUE_W1_SERVICE,
        _METAX_BM16_E512_ALL_ACTIVE_SHORT_QUEUE_W2_SERVICE,
        _METAX_BM64_E512_ALL_ACTIVE_SINGLE_TILE_W1_SERVICE,
        _METAX_BM64_E512_ALL_ACTIVE_SINGLE_TILE_W2_SERVICE,
        _METAX_BM16_ACTIVE_GRID_WIDE_N_SERVICE,
        _METAX_BM16_E256_SIXTEEN_ACTIVE_W2_SERVICE,
        _METAX_BM16_E256_SIXTEEN_ACTIVE_DEEP_W2_SERVICE,
        _METAX_BM16_SPARSE_PADDED_W2_SERVICE,
        _METAX_BM16_E512_SPARSE_PADDED_W2_SERVICE,
        _METAX_BM16_E512_FORTY_ACTIVE_W1_SERVICE,
        _METAX_BM16_E512_FORTY_ACTIVE_W2_SERVICE,
        _METAX_BM16_E512_FORTY_ACTIVE_K8_N64_W2_SERVICE,
        _METAX_BM16_E512_75_ACTIVE_80_MAX_W1_SERVICE,
        _METAX_BM16_E512_75_ACTIVE_485_MAX_W2_SERVICE,
        _METAX_BM16_E512_TWENTY_ACTIVE_W1_SERVICE,
        _METAX_BM16_E512_TWENTY_ACTIVE_W2_SERVICE,
        _METAX_BM16_E512_TWENTY_ACTIVE_K8_N64_W2_SERVICE,
        _METAX_BM16_E512_TEN_ACTIVE_W1_SERVICE,
        _METAX_BM16_E512_TEN_ACTIVE_W2_SERVICE,
        _METAX_BM16_E512_143_ACTIVE_490_MAX_W1_SERVICE,
        _METAX_BM16_E512_143_ACTIVE_490_MAX_W2_SERVICE,
        _METAX_BM16_E512_MID_SPARSE_W1_SERVICE,
        _METAX_BM16_E512_MID_SPARSE_W2_SERVICE,
        _METAX_BM16_E256_SPARSE_COLLIDING_W1_SERVICE,
        _METAX_BM16_E256_SPARSE_COLLIDING_W2_SERVICE,
        _METAX_BM16_E256_106_ACTIVE_248_MAX_W1_SERVICE,
        _METAX_BM16_E256_106_ACTIVE_248_MAX_W2_SERVICE,
        _METAX_BM16_31_ACTIVE_32_MAX_W1_SERVICE,
        _METAX_BM16_E128_31_ACTIVE_W2_SERVICE,
        _METAX_BM16_E128_53_ACTIVE_64_MAX_W1_SERVICE,
        _METAX_BM16_E128_53_ACTIVE_124_MAX_W2_SERVICE,
        _METAX_BM16_E128_TOPK8_16_ACTIVE_16_MAX_W1_SERVICE,
        _METAX_BM16_E128_TOPK8_16_ACTIVE_121_MAX_W2_SERVICE,
        _METAX_BM16_E128_TOPK16_16_ACTIVE_121_MAX_W2_SERVICE,
        _METAX_BM16_E128_TOPK16_16_ACTIVE_16_MAX_W1_SERVICE,
        _METAX_BM16_E128_TOPK16_152_MAX_W1_SERVICE,
        _METAX_BM16_E128_TOPK16_152_MAX_W2_SERVICE,
        _METAX_BM16_E128_TOPK16_64_MAX_W1_SERVICE,
        _METAX_BM16_E128_TOPK16_124_MAX_W2_SERVICE,
        _METAX_BM16_E128_TOPK16_128_MAX_W1_SERVICE,
        _METAX_BM16_E128_TOPK16_128_MAX_W2_SERVICE,
        _METAX_BM16_E128_TOPK16_136_MAX_W1_SERVICE,
        _METAX_BM16_E128_TOPK16_136_MAX_W2_SERVICE,
        _METAX_BM16_E128_TOPK16_184_MAX_W1_SERVICE,
        _METAX_BM16_E128_TOPK16_184_MAX_W2_SERVICE,
        _METAX_BM16_E128_TOPK16_248_MAX_W1_SERVICE,
        _METAX_BM16_E128_TOPK16_248_MAX_W2_SERVICE,
        _METAX_BM16_FOUR_ACTIVE_MID_K_W1_SERVICE,
        _METAX_BM16_FOUR_ACTIVE_MID_K_W2_SERVICE,
        _METAX_BM16_E128_EIGHT_ACTIVE_MID_K_W1_SERVICE,
        _METAX_BM16_E128_EIGHT_ACTIVE_MID_K_W2_SERVICE,
        _METAX_BM16_EIGHT_ACTIVE_MID_K_W2_SERVICE,
        _METAX_BM16_E32_SEVEN_ACTIVE_MID_K_W1_SERVICE,
        _METAX_BM16_E32_SEVEN_ACTIVE_MID_K_W2_SERVICE,
        _METAX_BM64_E32_32_ACTIVE_36_MAX_W1_SERVICE,
        _METAX_BM64_E32_32_ACTIVE_36_MAX_W2_SERVICE,
        _METAX_BM64_E32_32_ACTIVE_40_MAX_W1_SERVICE,
        _METAX_BM64_E32_32_ACTIVE_40_MAX_W2_SERVICE,
    ))
    declared = tuple(
        service for service in hardware.memory_access_class_services
        if service.service in service_names)
    if not declared and not require_exact:
        return None
    tile_m, tile_n, tile_k = _tile(kernel)
    raw_group_size = kernel.launch.parameters["group_size_m"]
    _, local_counts = _routing(kernel)
    populated_experts = sum(rows > 0 for rows in local_counts)
    routed_rows = sum(local_counts)
    populated_m_tiles = sum(
        math.ceil(rows / tile_m) for rows in local_counts if rows > 0)
    variant, source_rows, projection_k, projection_n = _projection(kernel)
    projection_n_tiles = math.ceil(projection_n / tile_n)
    if kernel.launch.grid_size % projection_n_tiles:
        raise ValueError(
            "MetaX grouped FUSED_MOE grid must contain whole M-tile rows")
    maximum_m_tiles = kernel.launch.grid_size // projection_n_tiles
    if (tile_m, tile_n, tile_k, raw_group_size) == (16, 32, 64, 1.0):
        projection_tile_class = (
            math.ceil(projection_k / tile_k), projection_n_tiles)
        if (source_rows == 16
                and routed_rows == 16
                and populated_experts == populated_m_tiles == 16
                and maximum_m_tiles == 241
                and projection_tile_class == (8, 64)):
            service_name = _METAX_BM16_E256_SIXTEEN_ACTIVE_W2_SERVICE
        elif (variant == "w2"
                and int(kernel.shape["experts"]) == 256
                and int(kernel.shape["topk"]) == 8
                and source_rows == routed_rows == 16
                and populated_experts == populated_m_tiles == 16
                and maximum_m_tiles == 241
                and projection_tile_class == (32, 224)):
            service_name = (
                _METAX_BM16_E256_SIXTEEN_ACTIVE_DEEP_W2_SERVICE)
        elif (source_rows == 80
                and populated_experts == populated_m_tiles == 75
                and maximum_m_tiles == 485
                and projection_tile_class == (8, 64)):
            service_name = _METAX_BM16_E512_SPARSE_PADDED_W2_SERVICE
        elif (int(kernel.shape["experts"]) == 512
                and int(kernel.shape["topk"]) == 10
                and variant == "w1"
                and source_rows == 4
                and routed_rows == 40
                and populated_experts == populated_m_tiles == 40
                and maximum_m_tiles == 40
                and projection_tile_class == (32, 32)):
            service_name = _METAX_BM16_E512_FORTY_ACTIVE_W1_SERVICE
        elif (int(kernel.shape["experts"]) == 512
                and int(kernel.shape["topk"]) == 10
                and variant == "w2"
                and source_rows == routed_rows == 40
                and populated_experts == populated_m_tiles == 40
                and maximum_m_tiles == 483
                and projection_tile_class == (8, 64)):
            service_name = _METAX_BM16_E512_FORTY_ACTIVE_K8_N64_W2_SERVICE
        elif (source_rows == 40
                and routed_rows == 40
                and populated_experts == populated_m_tiles == 40
                and maximum_m_tiles == 483
                and projection_tile_class == (16, 128)):
            service_name = _METAX_BM16_E512_FORTY_ACTIVE_W2_SERVICE
        elif (int(kernel.shape["experts"]) == 512
                and source_rows == 8
                and routed_rows == 80
                and populated_experts == populated_m_tiles == 75
                and maximum_m_tiles == 80
                and projection_tile_class == (64, 64)):
            service_name = _METAX_BM16_E512_75_ACTIVE_80_MAX_W1_SERVICE
        elif (int(kernel.shape["experts"]) == 512
                and source_rows == 80
                and routed_rows == 80
                and populated_experts == populated_m_tiles == 75
                and maximum_m_tiles == 485
                and projection_tile_class == (16, 128)):
            service_name = _METAX_BM16_E512_75_ACTIVE_485_MAX_W2_SERVICE
        elif (source_rows == 2
                and routed_rows == 20
                and populated_experts == populated_m_tiles == 20
                and maximum_m_tiles == 20
                and projection_tile_class == (64, 64)):
            service_name = _METAX_BM16_E512_TWENTY_ACTIVE_W1_SERVICE
        elif (int(kernel.shape["experts"]) == 512
                and int(kernel.shape["topk"]) == 10
                and variant == "w2"
                and source_rows == routed_rows == 20
                and populated_experts == populated_m_tiles == 20
                and maximum_m_tiles == 482
                and projection_tile_class == (8, 64)):
            service_name = _METAX_BM16_E512_TWENTY_ACTIVE_K8_N64_W2_SERVICE
        elif (source_rows == 20
                and routed_rows == 20
                and populated_experts == populated_m_tiles == 20
                and maximum_m_tiles == 482
                and projection_tile_class == (16, 128)):
            service_name = _METAX_BM16_E512_TWENTY_ACTIVE_W2_SERVICE
        elif (source_rows == 1
                and routed_rows == 10
                and populated_experts == populated_m_tiles == 10
                and maximum_m_tiles == 10
                and projection_tile_class == (64, 64)):
            service_name = _METAX_BM16_E512_TEN_ACTIVE_W1_SERVICE
        elif (source_rows == 10
                and routed_rows == 10
                and populated_experts == populated_m_tiles == 10
                and maximum_m_tiles == 10
                and projection_tile_class == (16, 128)):
            service_name = _METAX_BM16_E512_TEN_ACTIVE_W2_SERVICE
        elif (source_rows == 16
                and routed_rows == 160
                and populated_experts == populated_m_tiles == 143
                and maximum_m_tiles == 490
                and projection_tile_class == (32, 32)):
            service_name = _METAX_BM16_E512_143_ACTIVE_490_MAX_W1_SERVICE
        elif (source_rows == 160
                and routed_rows == 160
                and populated_experts == populated_m_tiles == 143
                and maximum_m_tiles == 490
                and projection_tile_class == (8, 64)):
            service_name = _METAX_BM16_E512_143_ACTIVE_490_MAX_W2_SERVICE
        elif (int(kernel.shape["experts"]) == 512
                and variant == "w1"
                and 16 < source_rows <= 64
                and routed_rows == 10 * source_rows
                and populated_experts == populated_m_tiles
                and 143 < populated_m_tiles <= 362
                and 490 < maximum_m_tiles <= 520
                and projection_tile_class == (32, 32)):
            service_name = _METAX_BM16_E512_MID_SPARSE_W1_SERVICE
        elif (int(kernel.shape["experts"]) == 512
                and variant == "w2"
                and 160 < source_rows <= 640
                and routed_rows == source_rows
                and populated_experts == populated_m_tiles
                and 143 < populated_m_tiles <= 362
                and 490 < maximum_m_tiles <= 520
                and projection_tile_class == (8, 64)):
            service_name = _METAX_BM16_E512_MID_SPARSE_W2_SERVICE
        elif (int(kernel.shape["experts"]) == 512
                and variant == "w1"
                and source_rows == 512
                and routed_rows == 5120
                and populated_experts == 512
                and populated_m_tiles == 521
                and maximum_m_tiles == 800
                and projection_tile_class == (32, 32)):
            service_name = _METAX_BM16_E512_ALL_ACTIVE_SHORT_QUEUE_W1_SERVICE
        elif (int(kernel.shape["experts"]) == 512
                and variant == "w2"
                and source_rows == routed_rows == 5120
                and populated_experts == 512
                and populated_m_tiles == 521
                and maximum_m_tiles == 800
                and projection_tile_class == (8, 64)):
            service_name = _METAX_BM16_E512_ALL_ACTIVE_SHORT_QUEUE_W2_SERVICE
        elif (source_rows == 8
                and routed_rows == 64
                and populated_experts == populated_m_tiles == 57
                and maximum_m_tiles == 64
                and projection_tile_class == (32, 32)):
            service_name = _METAX_BM16_E256_SPARSE_COLLIDING_W1_SERVICE
        elif (source_rows == 64
                and routed_rows == 64
                and populated_experts == populated_m_tiles == 57
                and maximum_m_tiles == 244
                and projection_tile_class == (8, 64)):
            service_name = _METAX_BM16_E256_SPARSE_COLLIDING_W2_SERVICE
        elif (source_rows == 16
                and routed_rows == 128
                and populated_experts == populated_m_tiles == 106
                and maximum_m_tiles == 248
                and projection_tile_class == (32, 32)):
            service_name = _METAX_BM16_E256_106_ACTIVE_248_MAX_W1_SERVICE
        elif (source_rows == 128
                and routed_rows == 128
                and populated_experts == populated_m_tiles == 106
                and maximum_m_tiles == 248
                and projection_tile_class == (8, 64)):
            service_name = _METAX_BM16_E256_106_ACTIVE_248_MAX_W2_SERVICE
        elif (source_rows < tile_m
                and routed_rows == 32
                and populated_experts == populated_m_tiles == 31
                and maximum_m_tiles == 32
                and projection_tile_class in ((32, 32), (32, 48))):
            service_name = _METAX_BM16_31_ACTIVE_32_MAX_W1_SERVICE
        elif (source_rows == 32
                and routed_rows == 32
                and populated_experts == populated_m_tiles == 31
                and maximum_m_tiles == 122
                and projection_tile_class == (12, 64)):
            service_name = _METAX_BM16_E128_31_ACTIVE_W2_SERVICE
        elif (int(kernel.shape["experts"]) == 128
                and source_rows == 8
                and routed_rows == 64
                and populated_experts == populated_m_tiles == 53
                and maximum_m_tiles == 64
                and projection_tile_class == (32, 48)):
            service_name = _METAX_BM16_E128_53_ACTIVE_64_MAX_W1_SERVICE
        elif (int(kernel.shape["experts"]) == 128
                and source_rows == 64
                and routed_rows == 64
                and populated_experts == populated_m_tiles == 53
                and maximum_m_tiles == 124
                and projection_tile_class == (12, 64)):
            service_name = _METAX_BM16_E128_53_ACTIVE_124_MAX_W2_SERVICE
        elif (variant == "w1"
                and int(kernel.shape["experts"]) == 128
                and int(kernel.shape["topk"]) == 8
                and source_rows == 2
                and routed_rows == 16
                and populated_experts == populated_m_tiles == 16
                and maximum_m_tiles == 16
                and projection_tile_class == (32, 48)):
            service_name = _METAX_BM16_E128_TOPK8_16_ACTIVE_16_MAX_W1_SERVICE
        elif (variant == "w2"
                and int(kernel.shape["experts"]) == 128
                and int(kernel.shape["topk"]) == 8
                and source_rows == routed_rows == 16
                and populated_experts == populated_m_tiles == 16
                and maximum_m_tiles == 121
                and projection_tile_class == (12, 64)):
            service_name = (
                _METAX_BM16_E128_TOPK8_16_ACTIVE_121_MAX_W2_SERVICE)
        elif (variant == "w2"
                and int(kernel.shape["experts"]) == 128
                and int(kernel.shape["topk"]) == 16
                and source_rows == routed_rows == 16
                and populated_experts == populated_m_tiles == 16
                and maximum_m_tiles == 121
                and projection_tile_class == (12, 64)):
            service_name = (
                _METAX_BM16_E128_TOPK16_16_ACTIVE_121_MAX_W2_SERVICE)
        elif (variant == "w1"
                and int(kernel.shape["experts"]) == 128
                and int(kernel.shape["topk"]) == 16
                and source_rows == 1
                and routed_rows == 16
                and populated_experts == populated_m_tiles == 16
                and maximum_m_tiles == 16
                and projection_tile_class == (32, 48)):
            service_name = _METAX_BM16_E128_TOPK16_16_ACTIVE_16_MAX_W1_SERVICE
        elif (int(kernel.shape["experts"]) == 128
                and int(kernel.shape["topk"]) == 16
                and int(kernel.shape["tokens"]) in (4, 8, 16, 32, 64, 128)
                and projection_tile_class in ((32, 48), (12, 64))):
            source_depth_services = {
                (4, 64, (32, 48)):
                    _METAX_BM16_E128_TOPK16_64_MAX_W1_SERVICE,
                (4, 124, (12, 64)):
                    _METAX_BM16_E128_TOPK16_124_MAX_W2_SERVICE,
                (8, 128, (32, 48)):
                    _METAX_BM16_E128_TOPK16_128_MAX_W1_SERVICE,
                (8, 128, (12, 64)):
                    _METAX_BM16_E128_TOPK16_128_MAX_W2_SERVICE,
                (16, 136, (32, 48)):
                    _METAX_BM16_E128_TOPK16_136_MAX_W1_SERVICE,
                (16, 136, (12, 64)):
                    _METAX_BM16_E128_TOPK16_136_MAX_W2_SERVICE,
                (32, 152, (32, 48)):
                    _METAX_BM16_E128_TOPK16_152_MAX_W1_SERVICE,
                (32, 152, (12, 64)):
                    _METAX_BM16_E128_TOPK16_152_MAX_W2_SERVICE,
                (64, 184, (32, 48)):
                    _METAX_BM16_E128_TOPK16_184_MAX_W1_SERVICE,
                (64, 184, (12, 64)):
                    _METAX_BM16_E128_TOPK16_184_MAX_W2_SERVICE,
                (128, 248, (32, 48)):
                    _METAX_BM16_E128_TOPK16_248_MAX_W1_SERVICE,
                (128, 248, (12, 64)):
                    _METAX_BM16_E128_TOPK16_248_MAX_W2_SERVICE,
            }
            source_depth_key = (
                int(kernel.shape["tokens"]),
                maximum_m_tiles,
                projection_tile_class,
            )
            if source_depth_key not in source_depth_services:
                return None
            active_tile_bounds = {
                4: (45, 58),
                8: (80, 92),
                16: (104, 120),
                32: (120, 132),
                64: (120, 136),
                128: (168, 190),
            }
            lower_active_tiles, upper_active_tiles = active_tile_bounds[
                int(kernel.shape["tokens"])]
            if not (lower_active_tiles <= populated_m_tiles
                    <= upper_active_tiles):
                return None
            service_name = source_depth_services[source_depth_key]
        elif (source_rows == 1
                and routed_rows == 4
                and populated_experts == populated_m_tiles == 4
                and maximum_m_tiles == 4
                and projection_tile_class == (45, 180)):
            service_name = _METAX_BM16_FOUR_ACTIVE_MID_K_W1_SERVICE
        elif (source_rows == 4
                and routed_rows == 4
                and populated_experts == populated_m_tiles == 4
                and maximum_m_tiles == 4
                and projection_tile_class == (45, 90)):
            service_name = _METAX_BM16_FOUR_ACTIVE_MID_K_W2_SERVICE
        elif (int(kernel.shape["experts"]) == 128
                and source_rows == 2
                and routed_rows == 8
                and populated_experts == populated_m_tiles == 8
                and maximum_m_tiles == 8
                and projection_tile_class == (45, 180)):
            service_name = _METAX_BM16_E128_EIGHT_ACTIVE_MID_K_W1_SERVICE
        elif (int(kernel.shape["experts"]) == 128
                and source_rows == 8
                and routed_rows == 8
                and populated_experts == populated_m_tiles == 8
                and maximum_m_tiles == 8
                and projection_tile_class == (45, 90)):
            service_name = _METAX_BM16_E128_EIGHT_ACTIVE_MID_K_W2_SERVICE
        elif (source_rows == 8
                and routed_rows == 8
                and populated_experts == populated_m_tiles == 8
                and maximum_m_tiles == 8
                and projection_tile_class == (12, 64)):
            service_name = _METAX_BM16_EIGHT_ACTIVE_MID_K_W2_SERVICE
        elif (source_rows == 2
                and routed_rows == 8
                and populated_experts == populated_m_tiles == 7
                and maximum_m_tiles == 8
                and projection_tile_class == (45, 180)):
            service_name = _METAX_BM16_E32_SEVEN_ACTIVE_MID_K_W1_SERVICE
        elif (source_rows == 8
                and routed_rows == 8
                and populated_experts == populated_m_tiles == 7
                and maximum_m_tiles == 8
                and projection_tile_class == (45, 90)):
            service_name = _METAX_BM16_E32_SEVEN_ACTIVE_MID_K_W2_SERVICE
        elif (source_rows == 32
                and populated_experts == populated_m_tiles == 31
                and maximum_m_tiles == 242
                and projection_tile_class == (8, 64)):
            service_name = _METAX_BM16_SPARSE_PADDED_W2_SERVICE
        elif (variant == "w2"
                and source_rows < tile_m
                and populated_m_tiles == populated_experts == routed_rows
                and projection_k <= projection_n
                and projection_tile_class[0] == 8):
            service_name = _METAX_BM16_ACTIVE_GRID_WIDE_N_SERVICE
        else:
            service_name = None
        if service_name is None:
            return None
    elif (tile_m, tile_n, tile_k, raw_group_size) != (64, 64, 32, 8.0):
        return None
    elif (populated_m_tiles == populated_experts == 8
            and maximum_m_tiles == 12
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (448, 64)):
        service_name = (
            _METAX_EIGHT_EXPERT_EIGHT_ACTIVE_TWELVE_MAX_W2_SERVICE)
    elif (populated_m_tiles == populated_experts == 8
            and maximum_m_tiles <= 10
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (192, 512)):
        service_name = _METAX_EIGHT_EXPERT_SINGLE_TILE_LARGE_W1_SERVICE
    elif (populated_m_tiles == populated_experts == 8
            and maximum_m_tiles <= 10
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (512, 96)):
        service_name = _METAX_EIGHT_EXPERT_SINGLE_TILE_LARGE_W2_SERVICE
    elif (populated_m_tiles == populated_experts == 8
            and maximum_m_tiles <= 9
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (128, 448)):
        service_name = _METAX_EIGHT_EXPERT_SMALL_SINGLE_TILE_W1_SERVICE
    elif (populated_m_tiles == populated_experts == 8
            and maximum_m_tiles <= 9
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (448, 64)):
        service_name = _METAX_EIGHT_EXPERT_SMALL_SINGLE_TILE_W2_SERVICE
    elif (populated_m_tiles == populated_experts == 8
            and routed_rows >= 2 * tile_m
            and (projection_k, projection_n) == (14336, 4096)):
        service_name = _METAX_SINGLE_TILE_OPERAND_LONG_K_SERVICE
    elif (populated_m_tiles == populated_experts == 8
            and routed_rows >= 2 * tile_m
            and (projection_k, projection_n) == (4096, 28672)):
        service_name = _METAX_SINGLE_TILE_OPERAND_WIDE_N_SERVICE
    elif (populated_experts == 8
            and populated_m_tiles == 21
            and maximum_m_tiles == 24
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (128, 448)):
        service_name = _METAX_EIGHT_EXPERT_TWENTY_ONE_TILE_W1_SERVICE
    elif (populated_experts == 8
            and populated_m_tiles == 21
            and maximum_m_tiles == 24
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (448, 64)):
        service_name = _METAX_EIGHT_EXPERT_TWENTY_ONE_TILE_W2_SERVICE
    elif (populated_experts == 8
            and populated_m_tiles == 20
            and maximum_m_tiles == 24
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (192, 512)):
        service_name = (
            _METAX_EIGHT_EXPERT_TWENTY_ACTIVE_TWENTY_FOUR_MAX_W1_SERVICE)
    elif (populated_experts == 8
            and populated_m_tiles == 20
            and maximum_m_tiles == 24
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (512, 96)):
        service_name = (
            _METAX_EIGHT_EXPERT_TWENTY_ACTIVE_TWENTY_FOUR_MAX_W2_SERVICE)
    elif populated_experts == 8 and populated_m_tiles == 12:
        projection_tile_class = (
            math.ceil(projection_k / tile_k),
            math.ceil(projection_n / tile_n),
        )
        service_name = (
            _METAX_EIGHT_EXPERT_TWELVE_TILE_K128_N448_W1_SERVICE
            if projection_tile_class == (128, 448)
            else _METAX_EIGHT_EXPERT_TWELVE_TILE_K192_N512_W1_SERVICE
            if projection_tile_class == (192, 512)
            else _METAX_EIGHT_EXPERT_TWELVE_TILE_W2_SERVICE
            if projection_tile_class == (448, 64)
            else _METAX_EIGHT_EXPERT_TWELVE_TILE_DEEP_W2_SERVICE
            if projection_tile_class == (512, 96)
            else None)
        if service_name is None:
            return None
    elif (populated_experts == populated_m_tiles == 32
            and maximum_m_tiles == 48
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (90, 90)):
        service_name = _METAX_E32_32_ACTIVE_48_MAX_W1_SERVICE
    elif (populated_experts == populated_m_tiles == 32
            and maximum_m_tiles == 48
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (90, 45)):
        service_name = _METAX_E32_32_ACTIVE_48_MAX_W2_SERVICE
    elif (int(kernel.shape["experts"]) == 32
            and populated_experts == populated_m_tiles == 32
            and routed_rows == 256
            and maximum_m_tiles == 36
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (90, 90)):
        service_name = _METAX_BM64_E32_32_ACTIVE_36_MAX_W1_SERVICE
    elif (int(kernel.shape["experts"]) == 32
            and populated_experts == populated_m_tiles == 32
            and routed_rows == 256
            and maximum_m_tiles == 36
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (90, 45)):
        service_name = _METAX_BM64_E32_32_ACTIVE_36_MAX_W2_SERVICE
    elif (int(kernel.shape["experts"]) == 32
            and variant == "w1"
            and source_rows == 128
            and routed_rows == 512
            and populated_experts == populated_m_tiles == 32
            and maximum_m_tiles == 40
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (90, 90)):
        service_name = _METAX_BM64_E32_32_ACTIVE_40_MAX_W1_SERVICE
    elif (int(kernel.shape["experts"]) == 32
            and variant == "w2"
            and source_rows == routed_rows == 512
            and populated_experts == populated_m_tiles == 32
            and maximum_m_tiles == 40
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (90, 45)):
        service_name = _METAX_BM64_E32_32_ACTIVE_40_MAX_W2_SERVICE
    elif (int(kernel.shape["experts"]) == 512
            and source_rows == routed_rows == 40960
            and populated_experts == 512
            and populated_m_tiles == 1010
            and maximum_m_tiles == 1144
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (16, 32)):
        service_name = _METAX_E512_1010_ACTIVE_1144_MAX_W2_SERVICE
    elif (int(kernel.shape["experts"]) == 512
            and variant == "w1"
            and source_rows == 1024
            and routed_rows == 10240
            and populated_experts == populated_m_tiles == 512
            and maximum_m_tiles == 664
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (64, 16)):
        service_name = _METAX_BM64_E512_ALL_ACTIVE_SINGLE_TILE_W1_SERVICE
    elif (int(kernel.shape["experts"]) == 512
            and variant == "w2"
            and source_rows == routed_rows == 10240
            and populated_experts == populated_m_tiles == 512
            and maximum_m_tiles == 664
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (16, 32)):
        service_name = _METAX_BM64_E512_ALL_ACTIVE_SINGLE_TILE_W2_SERVICE
    elif populated_m_tiles <= populated_experts:
        projection_tile_class = (
            math.ceil(projection_k / tile_k),
            math.ceil(projection_n / tile_n),
        )
        if (populated_experts == populated_m_tiles == 128
                and routed_rows == 4096
                and maximum_m_tiles == 190
                and source_rows == 512
                and int(kernel.shape["topk"]) == 8
                and projection_tile_class == (64, 24)):
            service_name = _METAX_E128_TOPK8_128_ACTIVE_190_MAX_W1_SERVICE
        elif (populated_experts == populated_m_tiles == 128
                and routed_rows == 4096
                and maximum_m_tiles == 190
                and source_rows == 256
                and int(kernel.shape["topk"]) == 16
                and projection_tile_class == (64, 24)):
            service_name = _METAX_E128_TOPK16_128_ACTIVE_190_MAX_W1_SERVICE
        elif (populated_experts == populated_m_tiles == 128
                and routed_rows == source_rows == 4096
                and maximum_m_tiles == 190
                and projection_tile_class == (24, 32)):
            service_name = _METAX_E128_128_ACTIVE_190_MAX_W2_SERVICE
        elif (populated_experts == populated_m_tiles == 128
                and maximum_m_tiles <= 158
                and projection_tile_class == (64, 24)):
            service_name = _METAX_E128_SINGLE_TILE_W1_SERVICE
        elif (populated_experts == populated_m_tiles == 128
                and maximum_m_tiles <= 158
                and projection_tile_class == (24, 32)):
            service_name = _METAX_E128_SINGLE_TILE_W2_SERVICE
        elif (populated_experts == populated_m_tiles == 128
                and maximum_m_tiles == 190
                and projection_tile_class == (90, 90)):
            service_name = _METAX_E128_SINGLE_TILE_MID_W1_SERVICE
        elif (populated_experts == populated_m_tiles == 128
                and maximum_m_tiles == 190
                and projection_tile_class == (90, 45)):
            service_name = _METAX_E128_SINGLE_TILE_MID_W2_SERVICE
        elif (populated_experts == populated_m_tiles == 128
                and maximum_m_tiles == 158
                and projection_tile_class == (128, 48)):
            service_name = _METAX_E128_SINGLE_TILE_LARGE_W1_SERVICE
        elif (populated_experts == populated_m_tiles == 128
                and maximum_m_tiles == 158
                and projection_tile_class == (48, 64)):
            service_name = _METAX_E128_SINGLE_TILE_LARGE_W2_SERVICE
        elif (populated_experts == populated_m_tiles == 256
                and maximum_m_tiles == 316
                and projection_tile_class == (64, 16)):
            service_name = _METAX_E256_SINGLE_TILE_W1_SERVICE
        elif (populated_experts == populated_m_tiles == 256
                and maximum_m_tiles == 316
                and projection_tile_class == (16, 32)):
            service_name = _METAX_E256_SINGLE_TILE_W2_SERVICE
        elif (populated_experts == populated_m_tiles == 256
                and maximum_m_tiles == 380
                and projection_tile_class == (64, 16)):
            service_name = _METAX_E256_SINGLE_TILE_MID_DEEP_W1_SERVICE
        elif (populated_experts == populated_m_tiles == 256
                and maximum_m_tiles == 380
                and projection_tile_class == (16, 32)):
            service_name = _METAX_E256_SINGLE_TILE_MID_DEEP_W2_SERVICE
        elif (populated_experts == populated_m_tiles == 256
                and maximum_m_tiles == 316
                and projection_tile_class == (224, 64)):
            service_name = _METAX_E256_SINGLE_TILE_LARGE_W1_SERVICE
        elif (populated_experts == populated_m_tiles == 256
                and maximum_m_tiles == 316
                and projection_tile_class == (64, 112)):
            service_name = _METAX_E256_SINGLE_TILE_LARGE_W2_SERVICE
        elif (populated_experts == populated_m_tiles == 256
                and maximum_m_tiles == 380
                and projection_tile_class == (224, 64)):
            service_name = _METAX_E256_SINGLE_TILE_LARGE_DEEP_W1_SERVICE
        elif (populated_experts == populated_m_tiles == 256
                and maximum_m_tiles == 380
                and projection_tile_class == (64, 112)):
            service_name = _METAX_E256_SINGLE_TILE_LARGE_DEEP_W2_SERVICE
        elif (populated_experts == populated_m_tiles == 512
                and maximum_m_tiles == 824
                and projection_tile_class == (128, 32)):
            service_name = _METAX_E512_SINGLE_TILE_W1_SERVICE
        elif (populated_experts == populated_m_tiles == 512
                and maximum_m_tiles == 824
                and projection_tile_class == (32, 64)):
            service_name = _METAX_E512_SINGLE_TILE_W2_SERVICE
        else:
            return None
    elif (populated_experts >= 4 * hardware.num_compute_units
            and populated_m_tiles <= 2 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (128, 32)):
        service_name = _METAX_GLOBAL_DEEP_OPERAND_LONG_K_SERVICE
    elif (populated_experts >= 4 * hardware.num_compute_units
            and populated_m_tiles <= 2 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (32, 64)):
        service_name = _METAX_GLOBAL_LARGE_OPERAND_WIDE_N_SERVICE
    elif (populated_experts >= 4 * hardware.num_compute_units
            and populated_m_tiles <= 2 * populated_experts):
        service_name = (
            _METAX_GROUPED_OPERAND_LONG_K_SERVICE
            if projection_k > projection_n
            else _METAX_GROUPED_OPERAND_WIDE_N_SERVICE)
    elif (populated_experts == 512
            and routed_rows == 327680
            and 10 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 11 * populated_experts
            and maximum_m_tiles == 5624
            and source_rows == 32768
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (64, 16)):
        service_name = _METAX_E512_DENSE_TEN_TO_ELEVEN_TILE_W1_SERVICE
    elif (populated_experts == 512
            and routed_rows == 327680
            and 10 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 11 * populated_experts
            and maximum_m_tiles == 5624
            and source_rows == 327680
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (16, 32)):
        service_name = _METAX_E512_DENSE_TEN_TO_ELEVEN_TILE_W2_SERVICE
    elif (populated_experts == 512
            and routed_rows == 327680
            and 10 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 11 * populated_experts
            and maximum_m_tiles == 5624
            and source_rows == 327680
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (32, 64)):
        service_name = _METAX_E512_DENSE_LARGE_W2_SERVICE
    elif (populated_experts >= 4 * hardware.num_compute_units
            and populated_m_tiles <= 11 * populated_experts):
        service_name = (
            _METAX_LONG_LIFETIME_OPERAND_LONG_K_SERVICE
            if projection_k > projection_n
            else _METAX_LONG_LIFETIME_OPERAND_WIDE_N_SERVICE)
    elif (populated_experts == 128
            and routed_rows == 16384
            and 315 <= populated_m_tiles <= 319
            and maximum_m_tiles == 382
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (64, 24)
            and source_rows == 2048
            and int(kernel.shape["topk"]) == 8):
        service_name = _METAX_E128_REPEATED_SOURCE_TOPK8_W1_SERVICE
    elif (populated_experts == 128
            and routed_rows == 16384
            and 315 <= populated_m_tiles <= 319
            and maximum_m_tiles == 382
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (64, 24)
            and source_rows == 1024
            and int(kernel.shape["topk"]) == 16):
        service_name = _METAX_E128_REPEATED_SOURCE_TOPK16_W1_SERVICE
    elif (populated_experts == 128
            and routed_rows == source_rows == 16384
            and 315 <= populated_m_tiles <= 319
            and maximum_m_tiles == 382
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (24, 32)):
        service_name = _METAX_E128_REPEATED_K24_N32_W2_SERVICE
    elif (populated_experts == 256
            and populated_m_tiles > 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (64, 16)):
        service_name = _METAX_E256_LONG_LIFETIME_MID_W1_SERVICE
    elif (populated_experts == 256
            and populated_m_tiles > 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (16, 32)):
        service_name = _METAX_E256_LONG_LIFETIME_MID_W2_SERVICE
    elif (populated_experts == 256
            and populated_m_tiles > 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (224, 64)):
        service_name = _METAX_E256_LONG_LIFETIME_LONG_K_SERVICE
    elif (populated_experts == 256
            and populated_m_tiles > 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (64, 112)):
        service_name = _METAX_E256_LONG_LIFETIME_WIDE_N_SERVICE
    elif (populated_experts == 256
            and 5 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (64, 16)):
        service_name = _METAX_E256_EIGHT_TILE_MID_W1_SERVICE
    elif (populated_experts == 256
            and 5 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (16, 32)):
        service_name = _METAX_E256_EIGHT_TILE_MID_W2_SERVICE
    elif (populated_experts == 256
            and 5 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (224, 64)):
        service_name = _METAX_E256_EIGHT_TILE_LONG_K_SERVICE
    elif (populated_experts == 256
            and 5 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (64, 112)):
        service_name = _METAX_E256_EIGHT_TILE_WIDE_N_SERVICE
    elif (populated_experts == 256
            and 4 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 5 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (64, 16)):
        service_name = _METAX_E256_FOUR_TILE_MID_LONG_K_SERVICE
    elif (populated_experts == 256
            and 4 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 5 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (16, 32)):
        service_name = _METAX_E256_FOUR_TILE_MID_WIDE_N_SERVICE
    elif (populated_experts == 256
            and 4 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 5 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (224, 64)):
        service_name = _METAX_E256_FOUR_TILE_LONG_K_SERVICE
    elif (populated_experts == 256
            and 4 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 5 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (64, 112)):
        service_name = _METAX_E256_FOUR_TILE_WIDE_N_SERVICE
    elif (populated_experts == 128
            and populated_m_tiles > 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (90, 90)):
        service_name = _METAX_E128_LONG_LIFETIME_W1_SERVICE
    elif (populated_experts == 128
            and populated_m_tiles > 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (90, 45)):
        service_name = _METAX_E128_LONG_LIFETIME_W2_SERVICE
    elif (populated_experts == 128
            and populated_m_tiles > 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (48, 64)):
        service_name = _METAX_E128_DEEP_W2_SERVICE
    elif (populated_experts == 128
            and 5 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 11 * populated_experts
            and int(kernel.shape["topk"]) == 16
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (64, 24)):
        service_name = _METAX_E128_TOPK16_EIGHT_TILE_W1_SERVICE
    elif (populated_experts == 128
            and 5 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (90, 90)):
        service_name = _METAX_E128_EIGHT_TILE_W1_SERVICE
    elif (populated_experts == 128
            and 5 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (90, 45)):
        service_name = _METAX_E128_EIGHT_TILE_W2_SERVICE
    elif (populated_experts == 128
            and 5 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (48, 64)):
        service_name = _METAX_E128_EIGHT_TILE_WIDE_N_W2_SERVICE
    elif (populated_experts == 128
            and populated_m_tiles == 573
            and maximum_m_tiles == 638
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (128, 48)):
        service_name = _METAX_E128_FOUR_TILE_LARGE_W1_SERVICE
    elif (populated_experts == 128
            and populated_m_tiles == 573
            and maximum_m_tiles == 638
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (48, 64)):
        service_name = _METAX_E128_FOUR_TILE_LARGE_W2_SERVICE
    elif (populated_experts == 128
            and 4 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 5 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (90, 90)):
        service_name = _METAX_E128_FOUR_TILE_W1_SERVICE
    elif (populated_experts == 128
            and 4 * populated_experts < populated_m_tiles
            and populated_m_tiles <= 5 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (90, 45)):
        service_name = _METAX_E128_FOUR_TILE_W2_SERVICE
    elif (populated_experts == 128
            and populated_m_tiles == 188
            and maximum_m_tiles == 254
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (128, 48)):
        service_name = _METAX_E128_188_ACTIVE_254_MAX_W1_SERVICE
    elif (populated_experts == 128
            and populated_m_tiles == 188
            and maximum_m_tiles == 254
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (48, 64)):
        service_name = _METAX_E128_188_ACTIVE_254_MAX_W2_SERVICE
    elif (populated_experts == 128
            and populated_experts < populated_m_tiles
            and populated_m_tiles <= 2 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (128, 48)):
        service_name = _METAX_E128_SPARSE_TWO_TILE_W1_SERVICE
    elif (populated_experts == 128
            and populated_experts < populated_m_tiles
            and populated_m_tiles <= 2 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (48, 64)):
        service_name = _METAX_E128_SPARSE_TWO_TILE_W2_SERVICE
    elif (populated_experts == 128
            and 2 * populated_experts < populated_m_tiles
            and 2 * populated_m_tiles <= 5 * populated_experts
            and maximum_m_tiles == 382
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (128, 48)):
        service_name = _METAX_E128_UPPER_TWO_TILE_W1_SERVICE
    elif (populated_experts == 128
            and 2 * populated_experts < populated_m_tiles
            and 2 * populated_m_tiles <= 5 * populated_experts
            and maximum_m_tiles == 382
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (48, 64)):
        service_name = _METAX_E128_UPPER_TWO_TILE_W2_SERVICE
    elif (populated_experts == 256
            and 2 * populated_experts < populated_m_tiles
            and 2 * populated_m_tiles <= 5 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (224, 64)):
        service_name = _METAX_E256_UPPER_TWO_TILE_LONG_K_SERVICE
    elif (populated_experts == 256
            and 2 * populated_experts < populated_m_tiles
            and 2 * populated_m_tiles <= 5 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (64, 112)):
        service_name = _METAX_E256_UPPER_TWO_TILE_WIDE_N_SERVICE
    elif (populated_m_tiles >= hardware.num_compute_units
            and 2 * populated_m_tiles <= 5 * populated_experts
            and projection_k > projection_n
            and math.ceil(projection_k / tile_k) == 64
            and math.ceil(projection_n / tile_n) == 16):
        service_name = _METAX_REPEATED_OPERAND_MID_LONG_K_SERVICE
    elif (populated_m_tiles >= hardware.num_compute_units
            and 2 * populated_m_tiles <= 5 * populated_experts
            and projection_k <= projection_n
            and math.ceil(projection_k / tile_k) == 16
            and math.ceil(projection_n / tile_n) == 32):
        service_name = _METAX_REPEATED_OPERAND_MID_WIDE_N_SERVICE
    elif (populated_m_tiles >= hardware.num_compute_units
            and 2 * populated_m_tiles <= 5 * populated_experts
            and projection_k > projection_n
            and math.ceil(projection_k / tile_k) >= 220):
        service_name = _METAX_REPEATED_OPERAND_DEEP_K_SERVICE
    elif (populated_m_tiles >= hardware.num_compute_units
            and 2 * populated_m_tiles <= 5 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (90, 45)):
        service_name = _METAX_REPEATED_OPERAND_BALANCED_N_SERVICE
    elif (populated_m_tiles >= hardware.num_compute_units
            and 2 * populated_m_tiles <= 5 * populated_experts
            and projection_k <= projection_n
            and math.ceil(projection_k / tile_k) >= 62):
        service_name = _METAX_REPEATED_OPERAND_WIDE_N_SERVICE
    elif (populated_experts == 8
            and populated_m_tiles == 68
            and maximum_m_tiles == 72
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (192, 512)):
        service_name = _METAX_EIGHT_EXPERT_68_ACTIVE_72_MAX_W1_SERVICE
    elif (populated_experts == 8
            and populated_m_tiles == 68
            and maximum_m_tiles == 72
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (512, 96)):
        service_name = _METAX_EIGHT_EXPERT_68_ACTIVE_72_MAX_W2_SERVICE
    elif (populated_experts == 8
            and populated_m_tiles == 68
            and maximum_m_tiles == 72
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (128, 448)):
        service_name = (
            _METAX_EIGHT_EXPERT_68_ACTIVE_72_MAX_K128_N448_W1_SERVICE)
    elif (populated_experts == 8
            and populated_m_tiles == 68
            and maximum_m_tiles == 72
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (448, 64)):
        service_name = (
            _METAX_EIGHT_EXPERT_68_ACTIVE_72_MAX_K448_N64_W2_SERVICE)
    elif (populated_experts == 32
            and populated_m_tiles == 47
            and maximum_m_tiles == 64
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (90, 90)):
        service_name = _METAX_E32_47_ACTIVE_64_MAX_W1_SERVICE
    elif (populated_experts == 32
            and populated_m_tiles == 47
            and maximum_m_tiles == 64
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (90, 45)):
        service_name = _METAX_E32_47_ACTIVE_64_MAX_W2_SERVICE
    elif (populated_experts == 32
            and populated_m_tiles == 78
            and maximum_m_tiles == 96
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (90, 90)):
        service_name = _METAX_E32_78_ACTIVE_96_MAX_W1_SERVICE
    elif (populated_experts == 32
            and populated_m_tiles == 78
            and maximum_m_tiles == 96
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (90, 45)):
        service_name = _METAX_E32_78_ACTIVE_96_MAX_W2_SERVICE
    elif (populated_experts == 32
            and populated_m_tiles == 143
            and maximum_m_tiles == 160
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (90, 90)):
        service_name = _METAX_E32_143_ACTIVE_160_MAX_W1_SERVICE
    elif (populated_experts == 32
            and populated_m_tiles == 143
            and maximum_m_tiles == 160
            and (
                math.ceil(projection_k / tile_k),
                projection_n_tiles,
            ) == (90, 45)):
        service_name = _METAX_E32_143_ACTIVE_160_MAX_W2_SERVICE
    elif (populated_experts == 8
            and populated_m_tiles > 11 * populated_experts
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) == (192, 512)):
        service_name = _METAX_EIGHT_EXPERT_STEADY_K192_N512_W1_SERVICE
    elif (populated_experts == 8
            and populated_m_tiles > 11 * populated_experts
            and projection_k <= projection_n
            and (
                math.ceil(projection_k / tile_k),
                math.ceil(projection_n / tile_n),
            ) in ((128, 448), (192, 512))):
        service_name = _METAX_EIGHT_EXPERT_STEADY_WIDE_N_SERVICE
    else:
        return None
    signature = dataclasses.replace(
        _gpu_grouped_operand_signature(kernel), access_class=service_name)
    matches = tuple(
        service for service in declared
        if service.service == service_name
        and service.access_kind == "read"
        and service.ingress_resource_role == "l2_cache"
        and service.signature == signature)
    if len(matches) != 1:
        raise _MissingExpertService(
            "MetaX multi-tile grouped operand pipeline requires one exact "
            f"{service_name!r} signature")
    return matches[0]


def _gpu_split_operand_signature(
        kernel: KernelSpec, service: str,
        operand_role: str) -> MemoryAccessClassSignature:
    """Return one exact BM64 hit/miss service signature."""

    combined = _gpu_grouped_operand_signature(kernel)
    if operand_role == "combined":
        logical_row_bytes = combined.logical_row_bytes
    elif operand_role == "weight":
        _, tile_n, tile_k = _tile(kernel)
        logical_row_bytes = (
            tile_k * tile_n * int(kernel.shape["dtype_bytes"]))
    else:
        raise ValueError(
            "GPU split operand role must be combined or weight")
    return dataclasses.replace(
        combined,
        access_class=service,
        logical_row_bytes=logical_row_bytes,
        operand_role=operand_role,
    )


def _gpu_split_operand_services(kernel: KernelSpec, hardware):
    """Resolve the complete exact BM64 L2-hit/weight-miss pair."""

    tile_m, _, _ = _tile(kernel)
    group_size_m = _gpu_group_size(kernel)
    _, source_rows, projection_k, _ = _projection(kernel)
    source_footprint_bytes = (
        source_rows * projection_k * _gpu_operand_element_bytes(kernel))
    _, local_counts = _routing(kernel)
    expert_m_tiles = tuple(
        math.ceil(rows / tile_m) for rows in local_counts if rows > 0)
    overlaps_weight_miss = (
        source_footprint_bytes <= hardware.l2_size_bytes
        and bool(expert_m_tiles)
        and all(2 <= tiles <= group_size_m for tiles in expert_m_tiles))
    weight_service = (
        _GROUPED_WEIGHT_OVERLAPPED_DRAM_MISS_SERVICE
        if overlaps_weight_miss
        else _GROUPED_OPERAND_PIPELINE_SERVICE)
    specifications = (
        (_GROUPED_OPERAND_PIPELINE_SERVICE, "combined"),
        (weight_service, "weight"),
    )
    signatures = tuple(
        _gpu_split_operand_signature(kernel, service, operand_role)
        for service, operand_role in specifications)
    matches = tuple(
        tuple(
            candidate
            for candidate in hardware.memory_access_class_services
            if candidate.service == service
            and candidate.access_kind == "read"
            and candidate.ingress_resource_role == "l2_cache"
            and candidate.signature == signature)
        for (service, _), signature in zip(specifications, signatures))
    if not any(matches):
        return None
    if any(len(values) != 1 for values in matches):
        raise _MissingExpertService(
            "GPU grouped operand L2-hit/weight-miss services must be "
            "complete and exact")
    return {
        operand_role: values[0]
        for (_, operand_role), values in zip(specifications, matches)
    }


def _uses_five_three_group(kernel):
    variant, source_rows, projection_k, projection_n = _projection(kernel)
    tile_m, tile_n, tile_k = _tile(kernel)
    return (variant == "w1"
            and int(kernel.shape["experts"]) == 256
            and int(kernel.shape["topk"]) == 8
            and source_rows >= 8192
            and (projection_k, projection_n) == (7168, 4096)
            and (tile_m, tile_n, tile_k, _gpu_group_size(kernel)) == (64, 64, 32, 8))


def _gpu_full_group_operand_services(kernel: KernelSpec, hardware):
    """Resolve exact complete-GSM8 services by weight-stream topology."""

    combined = _gpu_split_operand_signature(
        kernel, _GROUPED_OPERAND_PIPELINE_SERVICE, "combined")
    group_size_m = _gpu_group_size(kernel)
    services = {}
    for weight_streams in (
            value for value in _GROUPED_OPERAND_STREAM_COUNTS
                if value <= group_size_m):
        signature = dataclasses.replace(
            combined,
            logical_row_bytes=(
                    combined.logical_row_bytes * group_size_m),
            weight_streams_per_group=weight_streams,
        )
        matches = tuple(
            candidate
            for candidate in hardware.memory_access_class_services
            if candidate.service == _GROUPED_OPERAND_PIPELINE_SERVICE
            and candidate.access_kind == "read"
            and candidate.ingress_resource_role == "l2_cache"
            and candidate.signature == signature)
        if len(matches) > 1:
            raise ValueError(
                "GPU grouped operand repeats an exact full-group service")
        if matches:
            services[weight_streams] = matches[0]
    exact_five_three_services = tuple(
        service for service in hardware.memory_access_class_services
        if service.service == _NVIDIA_BM64_GSM8_FIVE_THREE_W1_SERVICE)
    if len(exact_five_three_services) > 1:
        raise ValueError(
            "GPU grouped operand repeats its exact 5+3 service")
    if exact_five_three_services:
        if not _uses_five_three_group(kernel):
            return services
        signature = dataclasses.replace(
            combined,
            access_class=_NVIDIA_BM64_GSM8_FIVE_THREE_W1_SERVICE,
            logical_row_bytes=combined.logical_row_bytes * group_size_m,
            weight_streams_per_group=2,
        )
        matches = tuple(
            service for service in exact_five_three_services
            if service.access_kind == "read"
            and service.ingress_resource_role == "l2_cache"
            and service.signature == signature)
        if len(matches) != 1:
            raise ValueError(
                "GPU grouped operand exact 5+3 service requires one "
                "matching signature")
        services[(5, 3)] = matches[0]
    if services and 1 not in services:
        raise _MissingExpertService(
            "GPU grouped operand mixed-stream services require the "
            "single-stream service")
    return services


def _gpu_full_group_operand_bytes_by_weight_streams(
        kernel: KernelSpec, *, projection_k: int,
        projection_n: int) -> dict:
    """Return complete-GSM8 operand bytes by distinct expert streams.

    Triton's source order flattens populated expert M tiles and forms fixed
    groups of ``GROUP_SIZE_M``.  The compact sequence of expert M-tile runs
    inside each full group carries its ordered weight-stream topology.
    Counting runs and tail-row padding is O(experts), without CTA expansion.
    """

    tile_m, tile_n, _ = _tile(kernel)
    group_size_m = _gpu_group_size(kernel)
    _, local_counts = _routing(kernel)
    populated_m_tiles = 0
    tile_runs_by_group = {}
    tail_padding_by_group = {}
    repeated_expert_boundary_groups = set()
    for count in local_counts:
        if count <= 0:
            continue
        expert_start = populated_m_tiles
        expert_m_tiles = math.ceil(count / tile_m)
        populated_m_tiles += expert_m_tiles
        first_group = expert_start // group_size_m
        last_group = (populated_m_tiles - 1) // group_size_m
        if first_group not in tile_runs_by_group:
            tile_runs_by_group[first_group] = []
        if first_group == last_group:
            tile_runs_by_group[first_group].append(expert_m_tiles)
        else:
            first_run = group_size_m - expert_start % group_size_m
            tile_runs_by_group[first_group].append(first_run)
            last_run = populated_m_tiles % group_size_m
            if last_run:
                if last_group not in tile_runs_by_group:
                    tile_runs_by_group[last_group] = []
                tile_runs_by_group[last_group].append(last_run)
        if expert_m_tiles > group_size_m + 1:
            repeated_expert_boundary_groups.update((
                expert_start // group_size_m,
                (populated_m_tiles - 1) // group_size_m,
            ))
        tail_rows = count % tile_m
        if tail_rows:
            group_index = (populated_m_tiles - 1) // group_size_m
            if group_index not in tail_padding_by_group:
                tail_padding_by_group[group_index] = 0
            tail_padding_by_group[group_index] += tile_m - tail_rows
    full_group_count = populated_m_tiles // group_size_m
    if full_group_count == 0:
        return {}
    group_count_by_topology = {1: 0}
    group_rows_by_topology = {1: 0}
    classified_topology_by_group = {}
    for group_index in range(full_group_count):
        tile_runs = tuple(
            tile_runs_by_group[group_index]
            if group_index in tile_runs_by_group else (group_size_m,))
        if sum(tile_runs) != group_size_m:
            raise AssertionError(
                "grouped FUSED_MOE full source group does not conserve M "
                "tiles")
        # A boundary can land exactly at the end of this GSM group.  The
        # compact tile-run sequence, unlike the old partial-boundary counter,
        # retains that source-order fact (e.g. the second run in 5+3).
        streams = len(tile_runs)
        if streams > group_size_m:
            raise ValueError(
                "grouped FUSED_MOE source group has too many weight streams")
        # The mixed-group source probes use a fixed fanout: every distinct B
        # stream owns the same number of M tiles in a complete GSM group.  A
        # stream count alone is not enough: e.g. 3+2+2+1 has four streams but
        # is not the measured 2+2+2+2 program.  Do not apply its service to
        # an uneven source topology.
        expected_run = group_size_m // streams
        is_uniform_exact_fanout = (
            streams in _GROUPED_OPERAND_STREAM_COUNTS
            and len(tile_runs) == streams
            and all(run == expected_run for run in tile_runs))
        topology = (
            streams if is_uniform_exact_fanout
            else (5, 3) if tile_runs == (5, 3) else None)
        if (topology is None
                or (streams > 1
                    and group_index in repeated_expert_boundary_groups)):
            continue
        classified_topology_by_group[group_index] = topology
        if topology not in group_count_by_topology:
            group_count_by_topology[topology] = 0
            group_rows_by_topology[topology] = 0
        group_count_by_topology[topology] += 1
        group_rows_by_topology[topology] += group_size_m * tile_m
    for group_index, padding_rows in tail_padding_by_group.items():
        if group_index not in classified_topology_by_group:
            continue
        topology = classified_topology_by_group[group_index]
        group_rows_by_topology[topology] -= padding_rows
    n_tiles = math.ceil(projection_n / tile_n)
    element_bytes = _gpu_operand_element_bytes(kernel)
    activation_replay, weight_replay = _gpu_operand_replay_factors(kernel)
    return {
        topology: float(
            n_tiles * projection_k * element_bytes * (
                group_rows * activation_replay
                + group_count_by_topology[topology]
                * group_size_m * tile_n * weight_replay))
        for topology, group_rows in group_rows_by_topology.items()
        if group_count_by_topology[topology] > 0
    }




def _full_group_hits(kernel, hardware, traffic, topologies):
    """Charge only complete W1 groups whose activation footprint exceeds L2.

    When a signature is absent, preflight needs cache replay only if the
    selected source actually issues groups with that topology.
    """
    variant, rows, k, n = _projection(kernel)
    if not topologies or variant != "w1" or rows * k * _gpu_operand_element_bytes(kernel) <= hardware.l2_size_bytes:
        return {}
    groups = _gpu_full_group_operand_bytes_by_weight_streams(kernel, projection_k=k, projection_n=n)
    if groups.keys().isdisjoint(topologies):
        return {}
    if traffic is None:
        traffic = _gpu_traffic_components(kernel, hardware)
    dram = traffic.activation_dram_read_bytes + traffic.weight_dram_read_bytes
    return {topology: amount - dram for topology, amount in groups.items()
            if topology in topologies and amount > dram}


def _gpu_grouped_operand_service_by_active_rows(kernel, hardware):
    """Return a complete exact masked-row service family when declared."""

    tile_m, tile_n, tile_k = _tile(kernel)
    raw_group_size = _gpu_group_size(kernel)
    matching = tuple(
        service
        for service in hardware.memory_access_class_services
        if service.service == _GROUPED_OPERAND_SERVICE
        and service.access_kind == "read"
        and service.ingress_resource_role == "l2_cache"
        and service.signature.dtype == kernel.dtype
        and service.signature.tile_m == tile_m
        and service.signature.tile_n == tile_n
        and service.signature.tile_k == tile_k
        and service.signature.operand_role == "combined"
        and service.signature.group_size_m == int(raw_group_size))
    if not matching:
        raise ValueError(
            "grouped FUSED_MOE has no exact hardware signature family")
    by_rows = {}
    width = tile_k * int(kernel.shape["dtype_bytes"])
    if width <= 0:
        raise ValueError("grouped FUSED_MOE operand row must have a positive byte width")
    for service in matching:
        # Invert (active_rows + tile_n) * K * element_bytes to find
        # candidate row counts. Still require an exact typed signature.
        columns, remainder = divmod(service.signature.logical_row_bytes, width)
        active_rows = columns - tile_n
        if (remainder or not 1 <= active_rows <= tile_m
                or service.signature != _gpu_grouped_operand_signature(kernel, active_rows)):
            continue
        if active_rows in by_rows:
            raise ValueError(
                "grouped FUSED_MOE repeats an exact masked-row service")
        by_rows[active_rows] = service
    if tile_m not in by_rows:
        raise ValueError(
            "grouped FUSED_MOE service family lacks its full-row signature")
    if len(by_rows) not in (1, tile_m):
        raise ValueError(
            "grouped FUSED_MOE masked-row service family must be complete")
    replay_fractions = {
        service.replay_to_dram_fraction for service in by_rows.values()}
    if len(replay_fractions) != 1:
        raise ValueError(
            "grouped FUSED_MOE masked-row services disagree on replay")
    return by_rows


def _cann_grouped_operand_signature(
        kernel: KernelSpec, service: str,
        operand_role: str) -> MemoryAccessClassSignature:
    """Return one exact full-tile AIC operand signature."""

    tile_m, tile_n, tile_k = _tile(kernel)
    element_bytes = int(kernel.shape["dtype_bytes"])
    if operand_role == "activation":
        logical_row_bytes = tile_m * tile_k * element_bytes
    elif operand_role == "weight":
        logical_row_bytes = tile_k * tile_n * element_bytes
    else:
        raise ValueError(
            "CANN GroupedMatmul operand role must be activation or weight")
    return MemoryAccessClassSignature(
        access_class=service,
        dtype=kernel.dtype,
        tile_m=tile_m,
        tile_k=tile_k,
        logical_row_bytes=logical_row_bytes,
        operand_role=operand_role,
        tile_n=tile_n,
        # This identifies one source descriptor service unit; it is not the
        # unused GPU launch ``group_size_m`` parameter.
        group_size_m=1,
    )


def _cann_grouped_operand_names(kernel):
    """Select the source descriptors before checking the hardware profile."""
    role, _, projection_k, projection_n = _projection(kernel)
    tile_m, tile_n, tile_k = _tile(kernel)
    parameters = kernel.launch.parameters
    b_l2_hit_service = _CANN_OPERAND_B_L2_HIT_SERVICE
    b_dram_miss_service = _CANN_OPERAND_B_DRAM_MISS_SERVICE
    b_program_names = ("cann_depth_b1", "cann_step_n", "cann_step_kb")
    if all(name in parameters for name in b_program_names):
        b_program = tuple(parameters[name] for name in b_program_names)
        if (all(
                not isinstance(value, bool)
                and isinstance(value, (int, float))
                and float(value).is_integer()
                and value > 0
                for value in b_program)
                and kernel.dtype == "bf16"
                and projection_k == 2880
                and (tile_n, tile_k) == (256, 64)
                and kernel.launch.grid_size == 24
                and int(parameters["cann_depth_b1"]) == (
                    2 * int(parameters["cann_step_n"])
                    * int(parameters["cann_step_kb"]))):
            b_l2_hit_service = (
                _CANN_OPERAND_B_K2880_STRIDE_L2_HIT_SERVICE)
    # CANN binds the B GlobalTensor before it selects the B L2 hint, and
    # binds that same 64x256 descriptor into Matmul after the hint.  Hence
    # the independent strided B ingress service applies to every DRAM miss
    # of these exact W2 programs; the source-order residency trace alone
    # decides whether a request is such a miss.  Unlike the K6144 service
    # below, this selection must not conflate the descriptor geometry with
    # the all-single-M condition that disables B caching.
    # The B descriptor is source-identical for every captured K2880 W2
    # program.  Select its service from that descriptor itself, rather than
    # maintaining a second base-M -> program table beside launch selection.
    # In particular M64 and M80 share this descriptor while their A streams
    # differ only in the amount of scheduled work.
    k2880_w2_b_descriptor_program = {
        "cann_depth_b1": 8,
        "cann_step_kb": 4,
        "cann_step_n": 1,
        "cann_db_l0b": 2,
    }
    _, local_counts = _routing(kernel)
    nonempty_local_rows = tuple(rows for rows in local_counts if rows > 0)
    if all(name in parameters for name in k2880_w2_b_descriptor_program):
        source_b_descriptor_matches = all(
            not isinstance(parameters[name], bool)
            and isinstance(parameters[name], (int, float))
            and float(parameters[name]).is_integer()
            and int(parameters[name]) == expected
            for name, expected in k2880_w2_b_descriptor_program.items())
        if (source_b_descriptor_matches
                and kernel.dtype == "bf16"
                and role == "w2"
                and projection_k == projection_n == 2880
                and kernel.launch.grid_size == 24):
            b_dram_miss_service = (
                _CANN_OPERAND_B_K2880_STRIDED_DRAM_MISS_SERVICE)
    expected_source_program = cann_grouped_matmul_k_program(
        tile_m, int(kernel.shape["tokens"]) * int(kernel.shape["topk"]))
    source_k6144_m1_program_matches = (
        expected_source_program is not None
        and all(
            name in parameters
            for name in CANN_GROUPED_MATMUL_K_PROGRAM_PARAMETER_NAMES)
        and all(
            not isinstance(parameters[name], bool)
            and isinstance(parameters[name], (int, float))
            and float(parameters[name]).is_integer()
            and int(parameters[name]) == expected
            for name, expected in zip(
                CANN_GROUPED_MATMUL_K_PROGRAM_PARAMETER_NAMES,
                expected_source_program)))
    if (source_k6144_m1_program_matches
            and kernel.dtype == "bf16"
            and role == "w1"
            and projection_k == 6144
            and kernel.launch.grid_size == 24
            and nonempty_local_rows
            and all(rows <= tile_m for rows in nonempty_local_rows)):
        b_dram_miss_service = (
            _CANN_OPERAND_B_K6144_M1_DRAM_MISS_SERVICE)
    # Full 128x64 A descriptors and 64x256 B descriptors have separate
    # measured pairs. Partial M/N/K descriptors use the byte path.
    names = []
    if projection_k >= tile_k:
        if tile_m == 128 and any(rows >= tile_m for rows in local_counts):
            names.extend(((_CANN_OPERAND_A_L2_HIT_SERVICE, "activation"),
                          (_CANN_OPERAND_A_DRAM_MISS_SERVICE, "activation")))
        if projection_n >= tile_n:
            names.extend(((b_l2_hit_service, "weight"), (b_dram_miss_service, "weight")))
    return names


def _cann_grouped_operand_matches(kernel, hardware):
    """Resolve complete descriptors by physical signature, including the B stride."""
    for name, role in _cann_grouped_operand_names(kernel):
        signature = _cann_grouped_operand_signature(kernel, name, role)
        match = None
        for candidate in hardware.memory_access_class_services:
            if (candidate.service != name or candidate.access_kind != "read"
                    or candidate.ingress_resource_role != "l2_cache"):
                continue
            observed = candidate.signature
            if role == "weight":
                # The B descriptor is baseK x baseN, independent of baseM.
                observed = dataclasses.replace(observed, tile_m=signature.tile_m)
            if observed == signature:
                if match is not None:
                    raise ValueError(f"CANN GroupedMatmul requires a unique operand service {name}")
                match = candidate
        yield name, match


def _cann_grouped_operand_services(kernel: KernelSpec, hardware):
    services = {}
    for name, service in _cann_grouped_operand_matches(kernel, hardware):
        if service is None:
            raise ValueError(f"CANN GroupedMatmul requires the operand service {name}")
        services[name] = service
    return services


_CANN_GROUP_SCAN = "cann_grouped_matmul_finite_group_scan_control"


def _cann_has_group_scan(scans, groups):
    return (_CANN_GROUP_SCAN in scans
            and groups in scans[_CANN_GROUP_SCAN]["service_time_s_by_request_size"])


def cann_expert_timing_gap(kernel, hardware):
    """The selected CANN program must retain its declared timing services."""
    if not hardware.has_task_duration_floor_for_task("aic"):
        return "CANN GroupedMatmul requires scheduling.aic_empty_kernel_duration_lut"
    program = _cann_grouped_k_program(kernel)
    for name, service in _cann_grouped_operand_matches(kernel, hardware):
        if service is None:
            return f"CANN GroupedMatmul requires the operand service {name}"
    scans = hardware.resource_by_role("compute_fma").exact_request_services
    groups = kernel.shape["experts"]
    # The finite scan is measured for these group counts. Outside the
    # reference domain an unmeasured count uses the zero-expert controller.
    if not _cann_has_group_scan(scans, groups):
        if groups in (8, 32, 128, 256, 512):
            return f"CANN GroupedMatmul requires {_CANN_GROUP_SCAN} for {groups} groups"
        zero = "cann_grouped_matmul_zero_expert_control"
        if program is not None and (zero not in scans or 1 not in scans[zero]["service_time_s_by_request_size"]):
            return f"CANN GroupedMatmul requires {zero}"
    if program is None:
        return None
    # The final N fragment is rounded to a whole 16-column Cube atom.
    _, tn, tk = _tile(kernel)
    _, _, k, n = _projection(kernel)
    if k >= tk and n > tn - 16 and hardware.aic_grouped_matmul_mte1_pair_completion_service is None:
        return "CANN GroupedMatmul requires aic_grouped_matmul_mte1_pair_completion_service"
    return None


def _apply_gpu_grouped_operand_downstream_replay(
        traffic: _GpuGroupedGemmTraffic,
        kernel: KernelSpec,
        hardware) -> _GpuGroupedGemmTraffic:
    """Map each operand's non-compulsory L2 replay to downstream reads."""

    service = _gpu_exact_grouped_operand_service(kernel, hardware)
    if service is None:
        return traffic
    if service.replay_to_dram_fraction is None:
        return traffic
    for role, l2_bytes, compulsory_bytes in (
            (
                "activation",
                traffic.activation_l2_read_bytes,
                traffic.activation_compulsory_read_bytes,
            ),
            (
                "weight",
                traffic.weight_l2_read_bytes,
                traffic.weight_compulsory_read_bytes,
            )):
        if compulsory_bytes < 0 or compulsory_bytes > l2_bytes:
            raise ValueError(
                f"grouped FUSED_MOE {role} compulsory bytes must be within "
                "its L2 request bytes")
    if (traffic.routed_weight_compulsory_read_bytes < 0
            or traffic.routed_weight_compulsory_read_bytes
            > traffic.routed_weight_l2_read_bytes):
        raise ValueError(
            "grouped FUSED_MOE routed-weight compulsory bytes must be within "
            "its L2 request bytes")
    if not math.isclose(
            traffic.routed_weight_dram_read_bytes,
            traffic.routed_weight_compulsory_read_bytes,
            rel_tol=1e-12, abs_tol=1e-6):
        raise ValueError(
            "grouped FUSED_MOE routed-weight DRAM bytes must retain only "
            "the unique source footprint")
    replay = service.replay_to_dram_fraction
    if replay is None:
        raise AssertionError("validated grouped operand replay is absent")
    return dataclasses.replace(
        traffic,
        activation_dram_read_bytes=(
            traffic.activation_compulsory_read_bytes
            + replay * (
                traffic.activation_l2_read_bytes
                - traffic.activation_compulsory_read_bytes)),
        weight_dram_read_bytes=(
            traffic.weight_compulsory_read_bytes
            + replay * (
                traffic.weight_l2_read_bytes
                - traffic.weight_compulsory_read_bytes)),
    )


def _gpu_grouped_weight_capacity_floor(
        kernel: KernelSpec, hardware, *, projection_k: int,
        projection_n: int, tile_m: int,
        local_counts: Tuple[int, ...], weight_l2_bytes: float,
        weight_compulsory_bytes: float) -> float:
    """Return the source-grouped lower bound on downstream weight reads.

    Triton's grouped-MoE program order keeps ``GROUP_SIZE_M`` consecutive M
    tiles in one source group.  An expert whose M tiles cross a group boundary
    can retain its weight matrix only while the distinct expert matrices in
    that group fit in L2.  When that footprint exceeds L2, the next group must
    stream the continuing expert again.  Count those group-boundary reloads
    from the routing histogram and matrix dimensions without expanding N/K
    CTAs or assuming a physical SM execution order.

    This floor is enabled only for the exact BM64 split hit/miss service.  Its
    independent probe establishes the two-slot source pipeline and strided
    weight-miss service; other GPU tile signatures retain the compulsory
    lower bound.
    """

    if (_gpu_split_operand_services(kernel, hardware) is None
            or int(kernel.attributes["expert_parallel_size"]) != 1):
        return weight_compulsory_bytes
    group_size_m = _gpu_group_size(kernel)
    weight_matrix_bytes = (
        projection_k * projection_n * _gpu_operand_element_bytes(kernel))
    if weight_matrix_bytes <= 0 or hardware.l2_size_bytes <= 0:
        raise ValueError(
            "grouped FUSED_MOE weight residency requires positive capacity")

    spans = []
    populated_m_tiles = 0
    for count in local_counts:
        if count <= 0:
            continue
        expert_m_tiles = math.ceil(count / tile_m)
        first_group = populated_m_tiles // group_size_m
        last_group = (
            populated_m_tiles + expert_m_tiles - 1) // group_size_m
        spans.append((first_group, last_group))
        populated_m_tiles += expert_m_tiles
    if not spans:
        return weight_compulsory_bytes

    group_count = math.ceil(populated_m_tiles / group_size_m)
    group_expert_delta = [0] * (group_count + 1)
    for first_group, last_group in spans:
        group_expert_delta[first_group] += 1
        group_expert_delta[last_group + 1] -= 1
    oversize_group_prefix = [0]
    group_experts = 0
    for group_index in range(group_count):
        group_experts += group_expert_delta[group_index]
        if group_experts <= 0:
            raise ValueError(
                "grouped FUSED_MOE populated M group has no expert")
        oversize_group_prefix.append(
            oversize_group_prefix[-1]
            + int(group_experts * weight_matrix_bytes
                  > hardware.l2_size_bytes))

    weight_matrix_loads = len(spans)
    for first_group, last_group in spans:
        # The first group is already represented by the compulsory matrix.
        # Every later over-capacity group forces one source-ordered reload.
        weight_matrix_loads += (
            oversize_group_prefix[last_group + 1]
            - oversize_group_prefix[first_group + 1])
    capacity_floor = float(weight_matrix_loads * weight_matrix_bytes)
    if capacity_floor < weight_compulsory_bytes:
        raise AssertionError(
            "grouped FUSED_MOE capacity floor lost compulsory weights")
    return min(weight_l2_bytes, capacity_floor)


def _gpu_observed_resident_ctas(kernel: KernelSpec, hardware):
    """Physical CTA capacity from complete launch resources, not placement.

    The same register/shared/thread/warp allocation bounds feed cache replay
    and operand progress. Missing optional observations leave capacity unbound.
    """
    parameters = kernel.launch.parameters
    if "registers_per_thread" not in parameters:
        return None
    shared = parameters["dynamic_shared_memory_bytes"] + parameters["static_shared_bytes"]
    if shared > hardware.max_smem_per_block_bytes:
        raise ValueError("FUSED_MOE observed CTA exceeds block shared capacity")
    warps = math.ceil(kernel.launch.block_size / hardware.parallel_width)
    unit = hardware.register_allocation_unit_per_warp
    registers_per_warp = math.ceil(
        parameters["registers_per_thread"] * hardware.parallel_width / unit) * unit
    residents = min(hardware.max_blocks_per_unit,
        hardware.max_smem_per_unit_bytes // int(shared),
        hardware.max_regs_per_unit // (warps * registers_per_warp),
        hardware.max_threads_per_unit // kernel.launch.block_size,
        hardware.max_warps_per_unit // warps)
    if residents < 1:
        raise ValueError("FUSED_MOE observed CTA exceeds unit capacity")
    return residents


def _gpu_grouped_tile_program_traffic(
        kernel: KernelSpec, hardware, *, projection_k: int,
        projection_n: int, tile_m: int, tile_n: int, tile_k: int,
        n_tiles: int, m_tiles: int, local_counts: Tuple[int, ...],
        element_bytes: int, output_element_bytes: int, output_rows: int,
        routed_rows: int):
    """Replay the grouped-MoE weight stream through the shared miss core.

    The launch retains the group width its source swizzle uses, so the
    program-to-tile order is a launch fact and the routing histogram states
    which rows each M tile owns.  That is the whole access sequence; the
    replacement decision behind it is the same core the dense family uses.
    A launch that retains no group width keeps the previous envelope.

    The weight stream is always priced here.  The activation stream depends
    on the projection: W2 consumes the post-activation routed buffer, where
    every local route is its own row, so an M tile's rows are a distinct
    physical object and the replay is exact.  W1 consumes source tokens, and
    the routing histogram does not retain which routes came from one token,
    so two routes of a token would be counted as two objects; that projection
    keeps its source-unique bound instead.
    """

    group_size_m = int(kernel.launch.parameters["group_size_m"])
    if group_size_m <= 0 or not any(local_counts):
        return None
    if _gpu_uses_naive_assignment(kernel):
        # The histogram does not retain token-order expert IDs. It cannot
        # supply this unsorted source's per-route cache-reuse sequence.
        return None
    residents = _gpu_observed_resident_ctas(kernel, hardware)
    # The miss core's wave is explicitly a resident CTA window. Retain the
    # old one-CTA approximation only when launch resources do not close it.
    ctas_per_unit = 1 if residents is None else residents
    populated_m_tiles = sum(math.ceil(count / tile_m) for count in local_counts)
    traffic = simulate_moe_tile_program(
        m_tiles=m_tiles, n_tiles=n_tiles, group_size_m=group_size_m,
        k_extent=projection_k, block_k=tile_k,
        n_extent=projection_n, block_n=tile_n,
        element_bytes=element_bytes,
        c_row_bytes=tile_n * output_element_bytes, block_m=tile_m,
        wave_size=min(populated_m_tiles * n_tiles,
            int(hardware.num_compute_units) * ctas_per_unit),
        tokens_per_expert=local_counts,
        capacity_bytes=int(hardware.l2_replacement_capacity_bytes),
        residency_profile=hardware.l2_replacement_residency_profile)
    return traffic


def _gpu_projection_output_rows(kernel, global_routed_rows, local_routed_rows):
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import filters_nonlocal_experts
    if kernel.attributes["expert_parallel_size"] == 1 or filters_nonlocal_experts(kernel):
        return local_routed_rows
    return global_routed_rows


def _rank_projection_input_rows(kernel, tokens, global_counts, local_counts):
    """Only W1 routes can share an input row. The histogram omits token IDs."""
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import rank_input_rows_lower_bound
    if max(global_counts) > tokens:
        raise ValueError("An aligned expert cannot receive more routes than input tokens")
    if kernel.variant == "w2":
        return sum(local_counts)
    if kernel.variant != "w1":
        raise ValueError("Grouped projection requires W1 or W2")
    return rank_input_rows_lower_bound(tokens, kernel.shape["topk"], global_counts, local_counts)


def _gpu_traffic_components(
        kernel: KernelSpec, hardware) -> _GpuGroupedGemmTraffic:
    return _gpu_traffic_and_tiles(kernel, hardware)[0]


def _gpu_projection_grid(kernel, projection_n, tile_m, tile_n, tile_k):
    """Validate the selected physical workspace before either projection."""
    grid_size = kernel.launch.grid_size
    n_tiles = math.ceil(projection_n / tile_n)
    if grid_size % n_tiles:
        raise ValueError(
            "FUSED_MOE launch grid must be divisible by N-tile count")
    m_tiles = grid_size // n_tiles
    if m_tiles <= 0:
        raise ValueError("FUSED_MOE launch grid does not contain an M tile")
    configured_rows = int(kernel.launch.parameters["padded_rows"])
    configured_m_tiles = math.ceil(configured_rows / tile_m)
    if m_tiles != configured_m_tiles:
        raise ValueError(
            "FUSED_MOE launch grid disagrees with configured padded_rows")
    if tile_k <= 0:
        raise ValueError(f"FUSED_MOE tile_k must be positive, got {tile_k}")
    return m_tiles, n_tiles


def _gpu_traffic_and_tiles(kernel: KernelSpec, hardware, *, issued_only=False):
    """Triton grouped-GEMM operand L2 and compulsory DRAM traffic.

    The launch grid covers the maximum routing workspace, while the kernel
    returns before loading operands for M tiles beyond
    ``num_tokens_post_padded``.  Within a populated tile, ``token_mask`` also
    suppresses activation loads and output stores for padding rows.  Traffic
    therefore follows semantic routed/source rows, not the max-EM launch
    extent or a fully populated BM tile.
    """

    if hardware.l2_size_bytes <= 0:
        raise ValueError("GPU FUSED_MOE requires positive L2 capacity")
    variant, source_rows, projection_k, projection_n = _projection(kernel)
    tile_m, tile_n, tile_k = _tile(kernel)
    global_counts, local_counts = _routing(kernel)
    experts = int(kernel.shape["experts"])
    m_tiles, n_tiles = _gpu_projection_grid(kernel, projection_n, tile_m, tile_n, tile_k)
    element_bytes = _gpu_operand_element_bytes(kernel)
    output_element_bytes = int(kernel.shape["dtype_bytes"])

    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import fused_moe_routed_tokens
    global_routed_rows = sum(global_counts)
    routed_tokens = fused_moe_routed_tokens(kernel)
    expected_routed_rows = routed_tokens * int(kernel.shape["topk"])
    if global_routed_rows != expected_routed_rows:
        raise ValueError(
            "FUSED_MOE routing count sum disagrees with live tokens * topk")
    global_populated_m_tiles = len(_gpu_valid_tile_rows(kernel, global_counts))
    if global_populated_m_tiles <= 0:
        raise ValueError(
            "FUSED_MOE routing must contain at least one populated M tile")
    if global_populated_m_tiles > m_tiles:
        raise ValueError(
            "FUSED_MOE populated M tiles exceed the configured launch grid")
    routed_rows = sum(local_counts)
    local_tile_rows = _gpu_valid_tile_rows(kernel, local_counts)
    populated_m_tiles = len(local_tile_rows)
    active_experts = sum(1 for count in local_counts if count > 0)

    # A is reloaded for each N tile, but token_mask admits only real routed
    # rows.  Every populated pid_m x pid_n program constructs and loads its
    # own B pointer stream.  The N coordinate is modulo N and has no N mask,
    # so a tail pid_n still issues the complete tile_n width (with wrapped
    # addresses).  C is masked in both M and N and therefore keeps only real
    # output columns. A foreign block mapped to -1 writes zeros. A caller
    # filtering before alignment never presents that block to the GEMM.
    activation_l2 = (
        routed_rows * projection_k * n_tiles * element_bytes)
    output_rows = _gpu_projection_output_rows(kernel, global_routed_rows, routed_rows)
    output_l2 = output_rows * projection_n * output_element_bytes
    if not (tile_m <= 16 or tile_m >= 32):
        raise ValueError(f"unsupported fused-MoE M tile: {tile_m}")
    weight_l2 = (
        populated_m_tiles * projection_k * n_tiles * tile_n * element_bytes)

    # These are requests at the L2 ingress, so an L2 hit does not erase the A
    # request.  Independent NVIDIA NCU observations and MetaX layer-1 byte
    # counters both retain the complete valid-row A base stream and one C
    # stream; compiler-specific operand replay counts differ by launch profile.
    activation_replay, weight_replay = _gpu_operand_replay_factors(kernel)
    activation_l2 *= activation_replay
    weight_l2 *= weight_replay
    if _aligned_rank_projection(kernel, hardware):
        local_source_rows = _rank_projection_input_rows(kernel, routed_tokens, global_counts, local_counts)
    elif variant == "w1":
        # The routing histogram does not retain source-token identities.  A
        # W1 input token contributes to at most ``topk`` local routes, so this
        # is the source-derived lower bound on unique rank-local input rows.
        local_source_rows = min(
            source_rows,
            math.ceil(routed_rows / int(kernel.shape["topk"])),
        )
    elif variant == "w2":
        # W2 consumes the post-activation routed buffer.  Every local route is
        # a distinct row even when several routes came from one source token.
        local_source_rows = routed_rows
    else:
        raise AssertionError(f"unexpected FUSED_MOE variant: {variant!r}")
    activation_compulsory = float(
        local_source_rows * projection_k * element_bytes)
    weight_compulsory = float(
        active_experts * projection_k * projection_n * element_bytes)
    routed_weight_l2, routed_weight_compulsory = (
        _source_routed_weight_read_traffic(
            kernel, routed_rows=float(routed_rows), n_tiles=n_tiles))
    output_compulsory = float(
        output_rows * projection_n * output_element_bytes)
    # Triton defines logical program groups but not physical AP/SM assignment.
    # Retain the uniquely addressed compulsory bytes generally.  For the
    # independently established BM64 two-slot service, additionally account
    # for source-group boundaries whose expert-weight footprint exceeds L2;
    # this remains a compact capacity floor, not a CTA-order cache replay.
    replay = _gpu_grouped_tile_program_traffic(
        kernel, hardware,
        projection_k=projection_k, projection_n=projection_n,
        tile_m=tile_m, tile_n=tile_n, tile_k=tile_k,
        n_tiles=n_tiles, m_tiles=m_tiles, local_counts=local_counts,
        element_bytes=element_bytes,
        output_element_bytes=output_element_bytes, output_rows=output_rows,
        routed_rows=routed_rows)
    activation_dram = activation_compulsory
    if not routed_rows:
        # With no local tiles there is no operand stream or cache order.
        weight_dram = 0.0
    elif issued_only and _gpu_uses_naive_assignment(kernel):
        # The histogram supplies distinct expert matrices but no token-order
        # reuse distances. The unmerged L2 stream above still counts each route.
        weight_dram = weight_compulsory
    elif replay is None and issued_only:
        raise ValueError("Aligned expert work requires populated routed tiles and their cache order")
    elif replay is None:
        weight_dram = _gpu_grouped_weight_capacity_floor(
            kernel,
            hardware,
            projection_k=projection_k,
            projection_n=projection_n,
            tile_m=tile_m,
            local_counts=local_counts,
            weight_l2_bytes=float(weight_l2),
            weight_compulsory_bytes=weight_compulsory,
        )
    else:
        weight_dram = float(replay.b_dram_bytes)
        if variant == "w2":
            activation_dram = float(replay.a_dram_bytes)
    traffic = _GpuGroupedGemmTraffic(
        activation_l2_read_bytes=float(activation_l2),
        weight_l2_read_bytes=float(weight_l2),
        routed_weight_l2_read_bytes=routed_weight_l2,
        output_l2_write_bytes=float(output_l2),
        activation_compulsory_read_bytes=activation_compulsory,
        weight_compulsory_read_bytes=weight_compulsory,
        routed_weight_compulsory_read_bytes=routed_weight_compulsory,
        activation_dram_read_bytes=activation_dram,
        weight_dram_read_bytes=weight_dram,
        routed_weight_dram_read_bytes=routed_weight_compulsory,
        output_dram_write_bytes=output_compulsory,
    )
    if not issued_only:
        traffic = _apply_gpu_grouped_operand_downstream_replay(
            traffic, kernel, hardware)
    validated_l2_miss_rate(
        traffic.dram_total_bytes, traffic.l2_total_bytes)
    assigned_tiles = populated_m_tiles if output_rows == routed_rows else global_populated_m_tiles
    return traffic, assigned_tiles, local_tile_rows


def _gpu_traffic(kernel: KernelSpec, hardware) -> Tuple[float, float, float]:
    """Return the legacy aggregate view of GPU grouped-GEMM traffic."""

    traffic = _gpu_traffic_components(kernel, hardware)
    return (
        traffic.l2_total_bytes,
        traffic.dram_total_bytes,
        traffic.compulsory_bytes,
    )


_SOURCE_COMPLETION_SERVICES = frozenset({
    _NVIDIA_BM16_H2880_31_ACTIVE_SERVICE,
    _NVIDIA_BM16_H2880_53_ACTIVE_SERVICE,
    _NVIDIA_BM16_E128_88_ACTIVE_128_MAX_W1_SERVICE,
    _NVIDIA_BM16_E128_88_ACTIVE_128_MAX_W2_SERVICE,
    _NVIDIA_BM16_E128_177_ACTIVE_248_MAX_W1_SERVICE,
    _NVIDIA_BM16_E128_177_ACTIVE_248_MAX_W2_SERVICE,
    _NVIDIA_BM16_E8_7_ACTIVE_8_MAX_W1_SERVICE,
    _NVIDIA_BM16_E8_7_ACTIVE_8_MAX_W2_SERVICE,
    _NVIDIA_BM16_E8_H6144_7_ACTIVE_8_MAX_W1_SERVICE,
    _NVIDIA_BM16_E8_H6144_7_ACTIVE_8_MAX_W2_SERVICE,
})


def _matches_grouped_gemm_pipeline(kernel, mechanism):
    tile_m, tile_n, tile_k = _tile(kernel)
    raw_group_size = _gpu_group_size(kernel)
    signature = (
        kernel.dtype,
        tile_m,
        tile_n,
        tile_k,
        int(raw_group_size),
        kernel.launch.block_size,
    )
    expected = (
        mechanism["dtype"],
        mechanism["tile_m"],
        mechanism["tile_n"],
        mechanism["tile_k"],
        mechanism["group_size_m"],
        mechanism["threads_per_cta"],
    )
    if signature != expected:
        return False
    variant, _, projection_k, _ = _projection(kernel)
    # A tile/thread match does not identify the compiled operand ring. An
    # observed launch may use a different stage count or register footprint
    # than the source program measured by this envelope.
    parameters = kernel.launch.parameters
    if ("dynamic_shared_memory_bytes" in parameters
            and parameters["dynamic_shared_memory_bytes"]
            != mechanism["dynamic_shared_memory_bytes_per_cta"]):
        return False
    if ("registers_per_thread" in parameters
            and parameters["registers_per_thread"]
            != mechanism["registers_per_thread_by_variant"][variant]):
        return False
    if (kernel.launch.tiling.pipeline_depth is not None
            and kernel.launch.tiling.pipeline_depth != mechanism["pipeline_depth"]):
        return False
    # Triton masks the final K iteration.  The aggregate traffic above uses
    # its logical, valid-K bytes, but this fixed-round pipeline envelope was
    # only independently established for complete K tiles.  Do not reject a
    # valid source launch or pretend that its partial round has the measured
    # complete-tile cadence.
    return projection_k % tile_k == 0


def expert_matrix_parameter_gap(kernel, hardware, compute):
    """Check memory ports and services of a selected GPU expert matrix."""
    from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import directional_l2_gap

    fp8 = _is_fp8_block_launch(kernel)
    if compute != "two_step":
        # MACA exposes one combined L2 rate. Logical FP8 counts only
        # compulsory external bytes, without a cache-residency claim.
        logical = compute == "operator_roofline"
        if hardware.supports_source_contract("maca_grouped_expert_control_reads") or (logical and fp8):
            return None
        local = writes = True
        if kernel.attributes["expert_parallel_size"] > 1:
            if fp8:
                local = writes = any(_fp8_block_counts(kernel)[0])
            else:
                counts, assigned = _routing(kernel)
                local = any(assigned)
                writes = bool(_gpu_projection_output_rows(kernel, sum(counts), sum(assigned)))
        # Even a filtered, empty rank reads the padded count. An
        # unfiltered rank also zeroes every nonlocal output row.
        return directional_l2_gap(hardware, "expert matrix", reads=not logical or local, writes=writes)

    if fp8:
        return fp8_expert_timing_gap(kernel, hardware)
    try:
        return _grouped_expert_timing_gap(kernel, hardware)
    except _MissingExpertService as error:
        return f"memory_access_class_services: {error}"


def expert_matrix_requires_rated_dram(kernel, hardware):
    """Check whether a peak expert call has positive external traffic.

    Impl-Aware pricing may omit timing services, but it still needs a declared
    DRAM peak whenever the selected physical work reaches external memory.
    Build the issued-only source ledger so this check does not request a
    Two-Step pipeline or consume a measured duration.
    """
    if hardware.has_rated_dram_bandwidth:
        return False
    if _is_fp8_block_launch(kernel):
        # SM90 FP8 source launches use the block model directly.  They do not
        # expose the legacy fused_moe_memory_access_program ABI, so rebuilding
        # a generic grouped source here would fail before the missing DRAM
        # peak can be reported.  The issued-only block model keeps control
        # reads and external traffic while avoiding any timing pipeline.
        inp, _ = _fp8_block_model(kernel, hardware, issued_only=True)
    else:
        inp, _ = FusedMoEPredictor()._grouped_input(kernel, hardware, issued_only=True)
    return bool(inp.demand_per_resource["dram"])


def _grouped_expert_timing_gap(kernel, hardware):
    """Qualify the physical source even when its timing record was removed."""
    if kernel.attributes["expert_parallel_size"] > 1 and not any(_routing(kernel)[1]):
        return None
    if hardware.supports_source_contract("sm90_grouped_expert_operand_service"):
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import grouped_gemm_tile_fields, h200_fused_moe_w2_clock_launch
        clock = hardware.h200_fused_moe_w2_active_sm_clock
        if _matches_w2_clock_launch(kernel, h200_fused_moe_w2_clock_launch()):
            if clock is None:
                return "scheduling.h200_fused_moe_w2_active_sm_clock is required for the observed W2 launch"
            # The independent byte-copy services require the nominal SM clock.
            if clock["sm_clock_hz"] != hardware.nominal_sm_freq_hz:
                return None
        if (*_tile(kernel), _gpu_group_size(kernel)) == (16, 32, 64, 1):
            if _gpu_exact_grouped_operand_service(kernel, hardware) is None:
                return f"memory_access_class_services requires {_GROUPED_OPERAND_SERVICE}"
            if hardware.grouped_gemm_tile_pipeline is None:
                text, integers, variants = grouped_gemm_tile_fields("vllm_0.24.0_triton_3.6_sm90")
                if _matches_grouped_gemm_pipeline(kernel, {**text, **integers, **variants}):
                    return "scheduling.grouped_gemm_tile_pipeline is required for the SM90 two-slot program"
        return _h200_expert_copy_gap(kernel, hardware)

    if hardware.supports_source_contract("maca_grouped_expert_control_reads"):
        pipeline = _metax_operand_pipeline_key(kernel)
        if pipeline is not None and getattr(hardware, pipeline) is None:
            return f"scheduling.{pipeline} is required for the selected grouped operand program"
        if hardware.metax_fused_moe_bm32_bf16_mma_occupancy is None and _uses_metax_bm32_mma(kernel, hardware):
            return "scheduling.metax_fused_moe_bm32_bf16_mma_occupancy is required for this BM32 grid"
        service = _metax_multi_tile_operand_pipeline_service(kernel, hardware, require_exact=True)
        tm, _, tk = _tile(kernel)
        if (service is None and (tm, tk) in ((16, 64), (64, 32))
                and _gpu_indirect_gather_service(kernel, hardware) is None):
            return "memory_access_class_services requires indirect_row_gather for the selected activation tile"
        return None

    service = _nvidia_source_depth_operand_service(kernel, hardware, require_exact=True)
    if service is not None and service.service in _SOURCE_COMPLETION_SERVICES:
        return None
    tile = (*_tile(kernel), _gpu_group_size(kernel))
    if tile == (64, 64, 32, 8) and service is None:
        if _gpu_split_operand_services(kernel, hardware) is None:
            return "memory_access_class_services requires the grouped L2-hit and weight-miss pair"
        expected = set(_GROUPED_OPERAND_STREAM_COUNTS)
        if _uses_five_three_group(kernel):
            expected.add((5, 3))
        missing = expected.difference(_gpu_full_group_operand_services(kernel, hardware))
        hits = _full_group_hits(kernel, hardware, None, missing)
        if hits:
            return f"memory_access_class_services requires full-group W1 weight streams {tuple(hits)}"
    if tile == (16, 32, 64, 1):
        if service is None and _gpu_exact_grouped_operand_service(kernel, hardware) is None:
            return f"memory_access_class_services requires {_GROUPED_OPERAND_SERVICE}"
        if hardware.grouped_gemm_tile_pipeline is None:
            from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import grouped_gemm_tile_fields
            text, integers, variants = grouped_gemm_tile_fields("vllm_0.11.0_triton_sm80")
            if _matches_grouped_gemm_pipeline(kernel, {**text, **integers, **variants}):
                return "scheduling.grouped_gemm_tile_pipeline is required for the SM80 two-slot program"
    return None


def _gpu_grouped_gemm_pipeline_envelope(
        kernel: KernelSpec, hardware,
        traffic: _GpuGroupedGemmTraffic
        ) -> Optional[GpuGroupedGemmPipelineEnvelopeDemand]:
    """Return the source-bound BM16 resident-wave K pipeline, when available."""

    mechanism = hardware.grouped_gemm_tile_pipeline
    if mechanism is None:
        return None
    if not _matches_grouped_gemm_pipeline(kernel, mechanism):
        return None
    tile_m, tile_n, tile_k = _tile(kernel)
    variant, _, projection_k, projection_n = _projection(kernel)
    resident_ctas_by_variant = mechanism[
        "resident_ctas_per_sm_by_variant"]
    if set(resident_ctas_by_variant) != {"w1", "w2"}:
        raise ValueError(
            "GPU grouped-GEMM pipeline must declare W1/W2 residency")
    resident_ctas_per_sm = resident_ctas_by_variant[variant]
    if (isinstance(resident_ctas_per_sm, bool)
            or not isinstance(resident_ctas_per_sm, int)
            or resident_ctas_per_sm <= 0):
        raise ValueError(
            "GPU grouped-GEMM variant residency must be a positive integer")
    _, local_counts = _routing(kernel)
    populated_m_tiles = len(_gpu_valid_tile_rows(kernel, local_counts))
    active_ctas = populated_m_tiles * math.ceil(projection_n / tile_n)
    if active_ctas == 0:
        if traffic.dram_read_bytes != 0.0:
            raise ValueError(
                "GPU grouped-GEMM has DRAM reads without an active CTA")
        return None
    return GpuGroupedGemmPipelineEnvelopeDemand(
        active_ctas=active_ctas,
        k_tiles=math.ceil(projection_k / tile_k),
        resident_ctas_per_sm=resident_ctas_per_sm,
        dram_read_bytes=traffic.dram_read_bytes,
    )


def _grouped_task_memory_bytes(kernel):
    """Partition source operand/output bytes in grouped program order.

    The routing census supplies each M tile's valid rows. The Triton group
    permutation selects M before N inside each group; empty reserved programs
    perform no matrix work. This is logical task order, not observed placement.
    """
    tm, tn, _ = _tile(kernel)
    _, _, k, n = _projection(kernel)
    _, counts = _routing(kernel)
    rows = _gpu_valid_tile_rows(kernel, counts)
    group_size = int(kernel.launch.parameters["group_size_m"])
    reserved_m = math.ceil(int(kernel.launch.parameters["padded_rows"]) / tm)
    element_bytes = _gpu_operand_element_bytes(kernel)
    output_bytes = int(kernel.shape["dtype_bytes"])
    a_replay, b_replay = _gpu_operand_replay_factors(kernel)
    result = []
    for first in range(0, len(rows), group_size):
        width = min(reserved_m - first, group_size)
        for column in range(0, n, tn):
            for row in rows[first:min(first + width, len(rows))]:
                result.append(((row * a_replay + tn * b_replay) * k * element_bytes,
                               row * min(tn, n - column) * output_bytes))
    return tuple(result)


def _compulsory_weight_request_topology(counts, *, tile_m, tile_n,
        projection_k, projection_n, element_bytes, group_size_m, wave_width):
    """Count first-touch requests sharing one cold weight stream per wave.

    Later waves are free in this optimistic progress work, including any
    cache eviction/reload. This changes neither cache replay nor DRAM bytes.
    The grouped source order and uniform populated wave remain analytical.
    """
    experts = tuple(e for e,count in enumerate(counts)
                    for _ in range(math.ceil(count/tile_m)))
    programs = tuple((expert, column)
        for first in range(0,len(experts),group_size_m)
        for column in range(0,projection_n,tile_n)
        for expert in experts[first:first+group_size_m])
    seen = set()
    requesting_bytes = unique_bytes = 0
    maximum_fanout = 0
    for first in range(0,len(programs),wave_width):
        pending = {}
        for key in programs[first:first+wave_width]:
            if key not in seen:
                if key not in pending:
                    pending[key] = 0
                pending[key] += 1
        for key,count in pending.items():
            _,column = key
            payload = min(tile_n,projection_n-column)*projection_k*element_bytes
            requesting_bytes += count*payload
            unique_bytes += payload
            maximum_fanout = max(maximum_fanout,count)
        seen.update(pending)
    return requesting_bytes, unique_bytes, maximum_fanout


def _resident_operand_pipeline_layout(kernel, hardware):
    depth = kernel.launch.tiling.pipeline_depth
    if (depth is None or kernel.attributes["expert_parallel_size"] != 1
            or hardware.gpu_store_completion_scope != "l2"
            or "dynamic_shared_memory_bytes" not in kernel.launch.parameters):
        return None
    shared = kernel.launch.parameters["dynamic_shared_memory_bytes"]
    tm, tn, tk = _tile(kernel)
    panel = (tm + tn) * tk * _gpu_operand_element_bytes(kernel)
    if shared != depth * panel or shared > hardware.max_smem_per_block_bytes:
        return None
    residents = _gpu_observed_resident_ctas(kernel, hardware)
    if residents is None:
        if shared > hardware.max_smem_per_unit_bytes // 2:
            # Older callers carry no register observation; only a one-CTA
            # shared-memory proof can admit their operand pipeline.
            residents = 1
        else:
            return None
    return depth, tm, tn, tk, panel, residents


def _has_observed_grouped_tile_progress(kernel, hardware):
    """Retained CTA dimensions and allocation constrain a source-level K loop."""
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe_naive import has_h200_bf16_controls

    if (kernel.launch.tiling.pipeline_depth is not None or not has_h200_bf16_controls(kernel)
            or kernel.attributes["expert_parallel_size"] != 1
            or hardware.gpu_store_completion_scope != "l2"):
        return False
    parameters = kernel.launch.parameters
    if any(name not in parameters for name in (
            "group_size_m", "registers_per_thread", "static_shared_bytes", "dynamic_shared_memory_bytes")):
        return False
    return _gpu_observed_resident_ctas(kernel, hardware) is not None


def has_h200_observed_grouped_moe_schedule(kernel, hardware) -> bool:
    """Check the retained grouped BF16 launch resources without pricing."""
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe_naive import has_h200_bf16_controls

    return (has_h200_bf16_controls(kernel)
        and (_resident_operand_pipeline_layout(kernel, hardware) is not None
             or _has_observed_grouped_tile_progress(kernel, hardware)))


def _expert_weight_topology(kernel, hardware, residents):
    _, local = _routing(kernel)
    _, _, k, n = _projection(kernel)
    tm, tn, _ = _tile(kernel)
    return _compulsory_weight_request_topology(
        local, tile_m=tm, tile_n=tn, projection_k=k, projection_n=n,
        element_bytes=_gpu_operand_element_bytes(kernel), group_size_m=_gpu_group_size(kernel),
        wave_width=int(hardware.num_compute_units) * residents)


def _h200_expert_copy_gap(kernel, hardware):
    """Check exactly the copy classes used by the selected BF16 program."""
    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import h200_expert_copy_grids

    if kernel.attributes["expert_parallel_size"] == 2:
        # Prepared EP2 uses only the finite cold-copy body. The EP1
        # resident ring, single-panel and coalesced probes do not apply.
        depth = kernel.launch.tiling.pipeline_depth
        tm, tn, tk = _tile(kernel)
    else:
        layout = _resident_operand_pipeline_layout(kernel, hardware)
        if layout is None:
            return None
        depth, tm, tn, tk, panel, residents = layout
    _, _, k, n = _projection(kernel)
    _, counts = _routing(kernel)
    threads, grid = kernel.launch.block_size, kernel.launch.grid_size
    width = _gpu_operand_element_bytes(kernel)
    panel_b = tn * tk * width
    stride = k * width
    covered = h200_expert_copy_grids()

    def signature(name, size):
        return MemoryAccessClassSignature(access_class=name, dtype=kernel.dtype,
            tile_m=tm, tile_k=tk, logical_row_bytes=size)

    def missing(sig, point):
        matches = [s for s in hardware.memory_access_class_services
                   if s.service == sig.access_class and s.access_kind == "read"
                   and s.ingress_resource_role == "l2_cache" and s.signature == sig]
        if len(matches) > 1:
            raise ValueError(f"Duplicate H200 copy service for {sig}")
        if not matches or (point is not None and (
                matches[0].logical_byte_capacity_per_s_by_grid_ctas is None
                or not any(g == point for g, _ in matches[0].logical_byte_capacity_per_s_by_grid_ctas))):
            where = "" if point is None else f" at grid {point}"
            return f"memory_access_class_services requires {sig}{where}"
        return None

    finite = signature(finite_copy_name(threads, depth, panel_b), stride)
    if finite in covered and grid in covered[finite]:
        gap = missing(finite, grid)
        if gap:
            return gap
    if kernel.attributes["expert_parallel_size"] == 2:
        return None

    # The ring requires a full chip. Single-panel probes use the populated
    # cohort, whereas finite and coalesced probes use the reserved grid.
    tasks = len(_gpu_valid_tile_rows(kernel, counts)) * math.ceil(n / tn)
    if ((threads, depth, residents, tm, tk, panel) == (256, 4, 1, 128, 64, 49152)
            and copy_ring_covers(math.ceil(k / tk), min(tasks, hardware.num_compute_units), hardware)):
        gap = missing(signature(copy_ring_name(threads, depth, residents), panel), None)
        if gap:
            return gap
    if depth == 1 and not _has_h200_fp32_router_epilogue(kernel):
        single = signature(single_panel_copy_name(threads, residents, panel_b), stride)
        if single in covered and tasks in covered[single]:
            return missing(single, tasks)
    if _gpu_uses_naive_assignment(kernel):
        return None

    # Reconstruct first-touch sharing only if a covered endpoint is missing.
    # A hole in either original probe leaves the pair outside the domain.
    gaps = {}
    for fanout in (1, 2, 4, 8, 16):
        sig = signature(coalesced_copy_name(threads, depth, panel_b, residents, fanout), stride)
        if sig in covered and grid in covered[sig]:
            gaps[fanout] = missing(sig, grid)
    if any(gaps.values()):
        endpoints = coalesced_copy_fanouts(*_expert_weight_topology(kernel, hardware, residents))
        if endpoints is not None:
            _, lower, upper = endpoints
            if lower in gaps and upper in gaps:
                return gaps[lower] or gaps[upper]
    return None


def _grouped_tile_work(inp, kernel, hardware, tasks, write):
    """Apply compiled shared-memory traffic and count packed output issues."""
    depth = kernel.launch.tiling.pipeline_depth
    _, _, k, _ = _projection(kernel)
    _, _, tk = _tile(kernel)
    output_relayout_bytes = 0.0
    output_conversion_warp_instructions = 0
    if all(field in kernel.launch.parameters for field in (
            "registers_per_thread", "static_shared_bytes", "dynamic_shared_memory_bytes")):
        per_task_bytes = observed_fused_moe_output_relayout_bytes(kernel, hardware)
        if per_task_bytes is not None:
            output_relayout_bytes = tasks * per_task_bytes
            output_bytes = next(node.bytes for node in write.nodes
                                if node.resource_role == "l2_cache")
            demand = dict(inp.demand_per_resource)
            # build_forward_demand already counts two SMEM transfers per
            # global byte. Keep its coarse operand proxy, replacing only the
            # valid-output contribution by the source's full padded tile.
            demand["smem"] += output_relayout_bytes - 2 * output_bytes
            inp = dataclasses.replace(inp, demand_per_resource=demand,
                limitations=inp.limitations + (
                    "moe_output_full_tile_shared_relayout_before_global_store",
                    "moe_output_conversion_execution_and_shared_bank_barrier_services_unpriced",))
    source_shared_work = None
    if depth == 1 and output_relayout_bytes == 0:
        shared_work = observed_fused_moe_operand_shared_work(kernel, hardware,
            assignment_mode="naive" if _gpu_uses_naive_assignment(kernel) else "aligned")
        if shared_work is not None:
            read_per_k, write_per_k, prologue_write, output_read, output_write = shared_work
            k_tiles = math.ceil(k / tk)
            source_shared_work = (tasks * (write_per_k * k_tiles + prologue_write),
                                  tasks * read_per_k * k_tiles,
                                  tasks * (output_read + output_write))
            demand = dict(inp.demand_per_resource)
            demand["smem"] = math.fsum(source_shared_work)
            inp = dataclasses.replace(inp, demand_per_resource=demand,
                limitations=inp.limitations + (
                    "moe_single_panel_shared_work_from_compiled_LDSM_LDGSTS_STSM_LDS",
                    "moe_single_panel_output_shared_read_is_full_tile_upper_bound",))
    per_task_conversion = source_fused_moe_output_conversion_warp_instructions(
        kernel, hardware)
    if per_task_conversion is not None:
        output_conversion_warp_instructions = tasks * per_task_conversion
    return inp, output_relayout_bytes, source_shared_work, output_conversion_warp_instructions


def _grouped_peak_issue_work(inp, kernel, hardware):
    """Keep instruction and shared work without constructing a timed ring."""
    write, = (p for p in inp.memory_paths if p.access_kind == "write")
    tasks = inp.work_blocks
    inp, _, _, conversions = _grouped_tile_work(inp, kernel, hardware, tasks, write)
    mode = "naive" if _gpu_uses_naive_assignment(kernel) else "aligned"
    _, _, k, _ = _projection(kernel)
    _, _, tk = _tile(kernel)
    inp, *_ = attach_matmul_issue_work(
        inp, hardware, task_count=tasks, k_tiles=math.ceil(k / tk),
        startup_entry_warp_instructions=observed_fused_moe_startup_entry_issue(
            kernel, hardware, assignment_mode=mode),
        matrix_preparation_source_work=observed_fused_moe_matrix_preparation_issue(
            kernel, hardware, assignment_mode=mode),
        output_conversion_warp_instructions=conversions)
    return inp


def _attach_resident_operand_pipeline(inp, kernel, hardware):
    """Use source-known stages in a capacity-conserving resident CTA schedule."""
    if inp.pipeline_plan is not None:
        return inp
    layout = _resident_operand_pipeline_layout(kernel, hardware)
    if layout is None:
        if not _has_observed_grouped_tile_progress(kernel, hardware):
            return inp
        tm, tn, tk = _tile(kernel)
        residents = _gpu_observed_resident_ctas(kernel, hardware)
    else:
        depth, tm, tn, tk, panel, residents = layout
    if {d.resource_role for d in inp.compute_demands} != {"compute_tensor"}:
        return inp
    reads = tuple(path for path in inp.memory_paths if path.access_kind == "read")
    writes = tuple(path for path in inp.memory_paths if path.access_kind == "write")
    if len(writes) != 1 or writes[0].access_class_demands:
        return inp
    if len(reads) == 1 and reads[0].name == "operand_read":
        # The gather binder already conserves and joins A/B requests, with
        # their existing typed services. Reuse that exact ingress rather than
        # discarding its evidence or requiring a second untyped merge.
        merged = reads[0]
    elif len(reads) == 2 and not any(path.access_class_demands for path in reads):
        merged = merge_operand_read_paths(reads)
    else:
        return inp
    _, _, k, n = _projection(kernel)
    counts, _ = _routing(kernel)
    tasks = len(_gpu_valid_tile_rows(kernel, counts)) * math.ceil(n / tn)
    inp = dataclasses.replace(inp, memory_paths=(merged, *writes))
    if layout is None:
        # Triton's loop reads its A/B tile then accumulates tl.dot for each
        # K pass. Retain that source order as a serial analytical projection
        # within each CTA. Independent resident CTAs still share each SM.
        # The single service slot here describes this projection; the launch
        # keeps its unknown compiled buffering and gets no ring-specific rate.
        timed = attach_recurrent_matmul_pipeline(inp, hardware, task_count=tasks,
            k_tiles=math.ceil(k / tk), buffer_slots=1, read_path_name=merged.name,
            write_path_name=writes[0].name, resident_ctas_per_unit=residents,
            task_memory_bytes=_grouped_task_memory_bytes(kernel))
        return dataclasses.replace(timed, limitations=timed.limitations + (
            "triton_grouped_source_order_K_panel_load_dot_accumulate_then_store",
            "compiled_operand_prefetch_unknown_no_intra_CTA_lookahead_in_projection",
            "CTA_residency_from_observed_registers_and_shared_allocation",
            "analytical_CTA_assignment_and_aggregate_cache_ratios"))
    if not merged.access_class_demands:
        inp = attach_async_copy_ring_capacity(inp, hardware,
            read_path_name=merged.name, dtype=kernel.dtype, tile_m=tm, tile_k=tk,
            panel_bytes=panel, buffer_slots=depth, resident_ctas_per_unit=residents,
            k_tiles=math.ceil(k / tk))
    (inp, output_relayout_bytes, source_shared_work,
     output_conversion_warp_instructions) = _grouped_tile_work(inp, kernel, hardware, tasks, writes[0])
    startup_issue = (None if merged.access_class_demands
        else observed_fused_moe_startup_entry_issue(kernel, hardware,
            assignment_mode="naive" if _gpu_uses_naive_assignment(kernel) else "aligned"))
    if depth == 1 and output_relayout_bytes == 0 and not _has_h200_fp32_router_epilogue(kernel):
        coarse = attach_single_panel_matmul_pipeline(inp, hardware,
            task_count=tasks, dtype=kernel.dtype, tile_m=tm, tile_k=tk,
            panel_bytes=tn * tk * _gpu_operand_element_bytes(kernel),
            resident_ctas_per_unit=residents, row_stride_bytes=k * _gpu_operand_element_bytes(kernel),
            read_path_name=merged.name, write_path_name=writes[0].name,
            startup_entry_warp_instructions=startup_issue,
            source_shared_work=source_shared_work,
            output_conversion_warp_instructions=output_conversion_warp_instructions)
        if coarse is not inp:
            return coarse
        if source_shared_work is not None:
            inp = dataclasses.replace(inp, limitations=inp.limitations + (
                "single_panel_compiled_shared_work_is_aggregate_without_cohort_admission",))
    inp = attach_recurrent_matmul_pipeline(inp, hardware,
        task_count=tasks, k_tiles=math.ceil(k / tk), buffer_slots=depth,
        read_path_name=merged.name, write_path_name=writes[0].name,
        resident_ctas_per_unit=residents, output_relayout_bytes=output_relayout_bytes,
        output_conversion_warp_instructions=output_conversion_warp_instructions,
        task_memory_bytes=_grouped_task_memory_bytes(kernel),
        startup_entry_warp_instructions=startup_issue,
        matrix_preparation_source_work=(
            None if merged.access_class_demands else
            observed_fused_moe_matrix_preparation_issue(kernel, hardware,
                assignment_mode="naive" if _gpu_uses_naive_assignment(kernel) else "aligned")))
    return dataclasses.replace(inp, limitations=inp.limitations + (
        ("moe_startup_entry_issue_is_conservative_static_lower_count"
         if startup_issue is not None else "moe_startup_entry_issue_unbound"),
        "moe_entry_startup_bulk_cta_stage_is_analytical",
        "moe_uniform_cta_worker_assignment_is_analytical",
        "moe_resident_cta_lanes_share_unit_capacity_equally",
        "moe_source_ordered_valid_rows_partition_operand_and_output_bytes",
        "moe_task_downstream_cache_ratios_remain_aggregate_approximations",
        "moe_store_retirement_at_l2_with_aggregate_dram_drain",
    ))


def _metax_operand_pipeline_key(kernel):
    """Match the measured domain independently of timing availability."""
    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import metax_grouped_operand_domain

    raw_group_size = _gpu_group_size(kernel)
    tile_m, tile_n, tile_k = _tile(kernel)
    launch_parameters = kernel.launch.parameters
    # Tile shape and block threads do not identify the compiled program on
    # their own: BM64/BN128/BK64 compiles to a four-warp and an eight-warp
    # variant with the same tile, threads and dynamic shared memory.  A launch
    # that does not record its compiled-program facts cannot be matched to a
    # measured mechanism at all.
    if not {"num_warps", "num_stages"}.issubset(launch_parameters):
        return None
    signature = (
        kernel.dtype,
        tile_m,
        tile_n,
        tile_k,
        int(raw_group_size),
        kernel.launch.block_size,
        int(launch_parameters["num_warps"]),
        int(launch_parameters["num_stages"]),
    )
    for candidate in METAX_GROUPED_OPERAND_PIPELINE_MECHANISM_KEYS:
        candidate_mechanism = metax_grouped_operand_domain(candidate)
        expected = (
            candidate_mechanism["dtype"],
            candidate_mechanism["tile_m"],
            candidate_mechanism["tile_n"],
            candidate_mechanism["tile_k"],
            candidate_mechanism["group_size_m"],
            candidate_mechanism["threads_per_cta"],
            candidate_mechanism["num_warps"],
            candidate_mechanism["num_stages"],
        )
        if signature == expected:
            break
    else:
        return None
    _, _, projection_k, _ = _projection(kernel)
    # The per-round service was only independently established for complete
    # K tiles; do not pretend a masked partial round has the measured
    # complete-tile cadence.
    if projection_k % tile_k:
        return None
    global_counts, local_counts = _routing(kernel)
    population_scope = candidate_mechanism["populated_expert_scope"]
    if population_scope == "global_route":
        population_counts = global_counts
    elif population_scope == "local_rank":
        population_counts = local_counts
    else:
        return None
    populated_experts = sum(rows > 0 for rows in population_counts)
    if not (
            candidate_mechanism["minimum_populated_experts"]
            <= populated_experts
            <= candidate_mechanism["maximum_populated_experts"]):
        return None
    # Each mechanism declares how many M tiles one populated expert may span
    # inside its measured domain.  Beyond that bound several M tiles share one
    # expert weight stream, which the sweep did not establish; keep the
    # generic memory model instead of extrapolating the measured cadence.
    maximum_expert_m_tiles = candidate_mechanism["maximum_expert_m_tiles"]
    if maximum_expert_m_tiles is not None:
        for rows in local_counts:
            if rows > 0 and math.ceil(rows / tile_m) > maximum_expert_m_tiles:
                return None
    return candidate


def _metax_grouped_operand_pipeline_envelope(
        kernel: KernelSpec, hardware,
        traffic: _GpuGroupedGemmTraffic
        ) -> Optional[MetaxGroupedOperandPipelineDemand]:
    """Return the C500 per-CTA serial grouped-operand-pipeline demand.

    One resident CTA per AP drains its expert's operand stream round by
    round; a synthetic-routing mechanism probe over non-production K/N
    geometry separates the fixed per-CTA span from the per-round service for
    one exact compiled tile signature, and the DRAM/latency round service is
    priced from independent hardware facts.  Each deployed tile signature
    needs its own measurement: BM16/BN64/BK128 and BM32/BN64/BK128 have
    different compiled resources, so a launch whose signature has no
    measured mechanism keeps the generic memory model rather than borrowing
    another signature's coefficients.  No production duration or case
    identity participates in any mechanism.
    """

    if not hardware.supports_source_contract("maca_grouped_expert_control_reads"):
        return None
    mechanism_key = _metax_operand_pipeline_key(kernel)
    if mechanism_key is None or getattr(hardware, mechanism_key) is None:
        return None
    _, _, projection_k, projection_n = _projection(kernel)
    tile_m, tile_n, tile_k = _tile(kernel)
    _, local_counts = _routing(kernel)
    populated_m_tiles = sum(
        math.ceil(rows / tile_m) for rows in local_counts if rows > 0)
    active_ctas = populated_m_tiles * math.ceil(projection_n / tile_n)
    if active_ctas == 0:
        if traffic.dram_read_bytes != 0.0:
            raise ValueError(
                "MetaX grouped-GEMM has DRAM reads without an active CTA")
        return None
    return MetaxGroupedOperandPipelineDemand(
        active_ctas=active_ctas,
        k_tiles=projection_k // tile_k,
        dram_read_bytes=traffic.dram_read_bytes,
        mechanism_key=mechanism_key,
    )


def _cann_grouped_matmul_traffic(
        kernel: KernelSpec,
        work: _CannGroupedMatmulWork,
        residency: Optional[_CannGroupedOperandResidency] = None
        ) -> _CannGroupedMatmulTraffic:
    """Return the CANN 8.5.1 AIC ingress and output byte contract.

    The version-bound launch-tile census predicts one activation slab per
    output-N tile and one N-tail-clipped weight slab per populated expert M
    tile.  Canonical non-duration counters validate that relation against
    GM-to-L1; the logical C output is separately validated against the AIC
    write interface.  Neither interface proves per-invocation DRAM residency,
    descriptor timing, or a FixPipe lifecycle.  No target duration or
    per-shape traffic table is consumed here.
    """

    _, _, projection_k, projection_n = _projection(kernel)
    _, local_counts = _routing(kernel)
    active_experts = sum(1 for count in local_counts if count > 0)
    element_bytes = int(kernel.shape["dtype_bytes"])
    per_expert_windows = kernel.attributes["expert_weight_tile_rows"]
    selected_window = float(kernel.launch.parameters["weight_tile_rows"])
    if per_expert_windows is not None or selected_window != 0.0:
        raise ValueError(
            "NPU FUSED_MOE cannot consume traffic-derived residency windows "
            "without source-backed descriptor semantics")
    if work.routed_rows != sum(local_counts):
        raise ValueError(
            "CANN GroupedMatmul traffic and Tensor work disagree on routed rows")
    if work.populated_m_tiles < active_experts or work.n_tiles <= 0:
        raise ValueError("CANN GroupedMatmul produced an invalid tile census")

    activation_compulsory = (
        work.routed_rows * projection_k * element_bytes)
    output = work.routed_rows * projection_n * element_bytes
    l2_read = (
        activation_compulsory * work.n_tiles
        + work.populated_m_tiles * projection_k * projection_n
        * element_bytes)
    if residency is None:
        # CANN publishes the tensor ABI and the MTE2 ingress census but not a
        # cross-AIC cache replacement schedule.  A tile-by-tile LRU replay
        # would make that unobserved schedule part of Forward.  Use the
        # semantic unique operand footprint as the downstream analytical
        # lower bound, retaining the complete source-visible L2 ingress
        # stream above.  This is the same resource-envelope treatment used by
        # the GPU grouped projection when an execution-order contract is not
        # available.
        dram_read = float(
            activation_compulsory
            + active_experts * projection_k * projection_n * element_bytes)
    else:
        if residency.l2_read_bytes != l2_read:
            raise ValueError(
                "CANN GroupedMatmul LRU and analytical L2 traffic disagree: "
                f"lru={residency.l2_read_bytes}, analytical={l2_read}")
        dram_read = float(residency.dram_read_bytes)
    traffic = _CannGroupedMatmulTraffic(
        activation_l2_read_bytes=float(
            activation_compulsory * work.n_tiles),
        weight_l2_read_bytes=float(
            work.populated_m_tiles * projection_k * projection_n
            * element_bytes),
        output_l2_write_bytes=float(output),
        dram_read_bytes=dram_read,
        dram_write_bytes=float(output),
    )
    return traffic





def _cann_grouped_operand_service_paths_from_paths(
        memory_paths: Tuple[MemoryPathDemand, ...],
        residency: _CannGroupedOperandResidency,
        services: dict[str, MemoryAccessClassService]) -> Tuple[MemoryPathDemand, ...]:
    """Annotate one completed CANN path tuple with operand services."""

    if not isinstance(memory_paths, tuple):
        raise TypeError("CANN grouped operand memory paths must be a tuple")
    if not services:
        return memory_paths
    read_path, = tuple(
        path for path in memory_paths if path.name == "mte2_read")
    if read_path.access_class_demands:
        raise ValueError("CANN grouped operand path already has a typed service")
    b_hits = sum(residency.b_hits_by_worker)
    b_misses = sum(residency.b_misses_by_worker)
    service_counts = {
        _CANN_OPERAND_A_L2_HIT_SERVICE: sum(residency.a_hits_by_worker),
        _CANN_OPERAND_A_DRAM_MISS_SERVICE: sum(residency.a_misses_by_worker),
        _CANN_OPERAND_B_L2_HIT_SERVICE: b_hits,
        _CANN_OPERAND_B_K2880_STRIDE_L2_HIT_SERVICE: b_hits,
        _CANN_OPERAND_B_DRAM_MISS_SERVICE: b_misses,
        _CANN_OPERAND_B_K2880_STRIDED_DRAM_MISS_SERVICE: b_misses,
        _CANN_OPERAND_B_K6144_M1_DRAM_MISS_SERVICE: b_misses,
    }
    demands = tuple(
        MemoryAccessClassDemand(
            service=service_name,
            ingress_resource_role=service.ingress_resource_role,
            logical_bytes=float(
                service_counts[service_name]
                * service.signature.logical_row_bytes),
            signature=service.signature,
        )
        for service_name, service in services.items()
        if service_counts[service_name] > 0
    )
    if not demands:
        return memory_paths
    l2_read_bytes = next(
        node.bytes for node in read_path.nodes
        if node.resource_role == "l2_cache")
    if math.fsum(demand.logical_bytes for demand in demands) > l2_read_bytes:
        raise AssertionError(
            "CANN grouped operand full descriptors exceed L2 ingress bytes")
    typed_read_path = dataclasses.replace(
        read_path,
        access_class_demands=demands,
    )
    paths = tuple(
        typed_read_path if path is read_path else path
        for path in memory_paths)
    return paths




def _cann_tile_class_census(residency, work):
    """Census the populated (M, N) tile classes across the AIC workers.

    Returns the sorted class keys, their index map, and each worker's count
    vector.  The two envelope callers name the returned keys differently
    (`class_keys` / `class_shapes`) but read the same triple; a residency plan
    with no populated class, or one whose census loses a worker, is a contract
    violation rather than an empty result.
    """

    class_keys = tuple(sorted({
        (logical_m, logical_n)
        for worker_classes in residency.tile_classes_by_worker
        for logical_m, logical_n, _ in worker_classes
    }))
    if not class_keys:
        raise ValueError("CANN GroupedMatmul has no populated tile classes")
    class_index = {key: index for index, key in enumerate(class_keys)}
    counts_by_worker = []
    for worker_classes in residency.tile_classes_by_worker:
        counts = [0] * len(class_keys)
        for logical_m, logical_n, count in worker_classes:
            counts[class_index[(logical_m, logical_n)]] = count
        counts_by_worker.append(tuple(counts))
    if len(counts_by_worker) != work.worker_count:
        raise AssertionError("CANN tile class census lost an AIC worker")
    return class_keys, class_index, counts_by_worker




def _cann_grouped_k_program(kernel):
    """Validate a supplied K program independently of the operand services."""
    program_names = CANN_GROUPED_MATMUL_K_PROGRAM_PARAMETER_NAMES
    present = tuple(name in kernel.launch.parameters for name in program_names)
    if any(present) and not all(present):
        raise ValueError(
            "CANN GroupedMatmul launch has an incomplete K program")
    if not any(present):
        return None
    program = {}
    for name in program_names:
        value = kernel.launch.parameters[name]
        if not float(value).is_integer() or value <= 0:
            raise ValueError(
                f"CANN GroupedMatmul launch {name} must be a positive integer")
        program[name] = int(value)
    if program["cann_step_m"] != 1 or program["cann_step_n"] != 1:
        raise ValueError(
            "CANN GroupedMatmul analytical envelope requires unit M/N steps")
    if (program["cann_depth_a1"]
            % (program["cann_step_m"] * program["cann_step_ka"])
            or program["cann_depth_b1"]
            % (program["cann_step_n"] * program["cann_step_kb"])):
        raise ValueError(
            "CANN GroupedMatmul L1 depth must contain complete K groups")
    if program["cann_db_l0c"] != 1:
        raise ValueError(
            "CANN GroupedMatmul analytical envelope requires captured L0C")
    return program


def _cann_grouped_matmul_envelope_demand(
        kernel: KernelSpec, work: _CannGroupedMatmulWork,
        residency: _CannGroupedOperandResidency) -> Optional[CannGroupedMatmulEnvelopeDemand]:
    """Return the analytical source histogram used by Forward on 910B."""

    program = _cann_grouped_k_program(kernel)
    if program is None:
        return None
    class_shapes, class_index, counts_by_worker = _cann_tile_class_census(
        residency, work)
    a_hit_fraction, b_hit_fraction = (
        _cann_grouped_operand_hit_fractions(kernel, residency))
    role, _, projection_k, projection_n = _projection(kernel)
    source_projection_n = (
        projection_n // 2 if role == "w1" else projection_n)
    _, local_counts = _routing(kernel)
    tile_m, tile_n, tile_k = _tile(kernel)

    # ``GMMProcess`` issues each expert's MN tiles in its source diagonal
    # order and advances the AIC ring across expert boundaries.  Preserve the
    # order as compact runs, rather than materialising one Pipeline task per
    # CTA.  The controller recurrence consumes this exact static program;
    # counts_by_worker remains the independent conservation check above.
    source_runs_by_worker = [[] for _ in range(work.worker_count)]
    ring_offset = 0
    # The source program walks the full W1 output width.  The envelope's
    # source_projection_n retains the pre-existing per-projection service
    # field, while its histogram (and therefore this controller program)
    # covers both W1 halves exactly once.
    n_tiles = math.ceil(projection_n / tile_n)
    for rows in local_counts:
        if rows == 0:
            continue
        m_tiles = math.ceil(rows / tile_m)
        expert_tile_count = m_tiles * n_tiles
        for relative_block, (m_index, n_index) in enumerate(
                _cann_mn_block_order(m_tiles, n_tiles)):
            logical_m = min(tile_m, rows - m_index * tile_m)
            logical_n = min(tile_n, projection_n - n_index * tile_n)
            source_class_index = class_index[(logical_m, logical_n)]
            worker = (ring_offset + relative_block) % work.worker_count
            worker_runs = source_runs_by_worker[worker]
            if (worker_runs
                    and worker_runs[-1][0] == source_class_index):
                worker_runs[-1] = (
                    source_class_index, worker_runs[-1][1] + 1)
            else:
                worker_runs.append((source_class_index, 1))
        ring_offset = (ring_offset + expert_tile_count) % work.worker_count
    return CannGroupedMatmulEnvelopeDemand(
        worker_count=work.worker_count,
        zero_expert_count=sum(rows == 0 for rows in local_counts),
        class_shapes=class_shapes,
        counts_by_worker=tuple(counts_by_worker),
        source_class_runs_by_worker=tuple(
            tuple(runs) for runs in source_runs_by_worker),
        projection_k=projection_k,
        projection_n=source_projection_n,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        a_step_k_tiles=program["cann_step_ka"],
        b_step_k_tiles=program["cann_step_kb"],
        a1_buffer_slots=(
            program["cann_depth_a1"]
            // (program["cann_step_m"] * program["cann_step_ka"])),
        b1_buffer_slots=(
            program["cann_depth_b1"]
            // (program["cann_step_n"] * program["cann_step_kb"])),
        l0a_buffer_slots=program["cann_db_l0a"],
        l0b_buffer_slots=program["cann_db_l0b"],
        l0c_buffer_slots=program["cann_db_l0c"],
        dtype=kernel.dtype,
        element_bytes=int(kernel.shape["dtype_bytes"]),
        tensor_operations=float(work.tensor_operations),
        a_l2_hit_fraction=a_hit_fraction,
        b_l2_hit_fraction=b_hit_fraction,
    )




def _prepared_expert_operands(inp):
    """One A/B ingress per populated matrix, including cache replay."""
    reads = tuple(path for path in inp.memory_paths if path.access_kind == "read")
    writes = tuple(path for path in inp.memory_paths if path.access_kind == "write")
    if len(reads) != 2 or len(writes) != 1 or writes[0].access_class_demands:
        raise NotImplementedError("prepared expert requires A/B ingress and one untyped output")
    return dataclasses.replace(inp, memory_paths=(merge_operand_read_paths(reads), *writes))


def _attach_prepared_expert_operand_pipeline(inp, kernel, hardware):
    """Coarse local-CTA progress with all original EP output traffic retained."""
    if (hardware.prepared_moe_operand_resources is None or kernel.dtype != "bf16"
            or kernel.launch.algorithm not in (
                "vllm_0_30_sm90_unquantized_aligned_w1", "vllm_0_30_sm90_unquantized_aligned_w2")
            or kernel.attributes["expert_parallel_size"] != 2):
        return inp
    parameters = kernel.launch.parameters
    required = ("registers_per_thread", "static_shared_bytes", "dynamic_shared_memory_bytes")
    if any(name not in parameters for name in required):
        return dataclasses.replace(inp, limitations=inp.limitations + (
            "moe_prepared_resident_operand_resource_class_unbound",))
    tm, tn, tk = _tile(kernel)
    depth = kernel.launch.tiling.pipeline_depth
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import filters_nonlocal_experts, validate_prepared_expert_ring
    validate_prepared_expert_ring(kernel)
    residents = _gpu_observed_resident_ctas(kernel, hardware)
    _, local_counts = _routing(kernel)
    _, _, k, n = _projection(kernel)
    tasks = sum(math.ceil(count / tm) for count in local_counts) * math.ceil(n / tn)
    if not tasks:
        return dataclasses.replace(inp, limitations=inp.limitations + (
            "moe_prepared_no_local_matrix_tasks_retains_aggregate_zero_output",))
    if inp.pipeline_plan is not None or {d.resource_role for d in inp.compute_demands} != {"compute_tensor"}:
        raise NotImplementedError("prepared expert recurrent progress requires one unassigned Tensor stage")
    inp = _prepared_expert_operands(inp)
    operand, output = inp.memory_paths
    structured = dataclasses.replace(
        inp, limitations=inp.limitations + (
            "moe_prepared_operand_resource_class_modeled_not_native_attestation",
            "moe_prepared_uniform_local_CTA_cohort_and_equal_unit_capacity_share",
            ("moe_prepared_assignment_filters_nonlocal_routes_before_alignment" if filters_nonlocal_experts(kernel)
             else "moe_prepared_global_nonlocal_zero_output_bytes_amortized_over_local_matrix_tasks"),
            "moe_prepared_inactive_CTA_placement_output_conversion_and_control_latency_unbound"))
    return attach_recurrent_matmul_pipeline(structured, hardware,
        task_count=tasks, k_tiles=math.ceil(k / tk), buffer_slots=depth,
        read_path_name=operand.name, write_path_name=output.name,
        resident_ctas_per_unit=residents)


def _prepared_expert_layout(kernel):
    """The prepared BF16 selector launches for the aligned capacity.

    The two histograms affect operand and sorting work, never the reserved
    grid or align workspace. Keep all other attributes, in particular
    the rank, shard, live row count, padded shape and source profile.
    """
    return {**vars(kernel), "attributes": {name: value for name, value in kernel.attributes.items()
            if name not in ("tokens_per_expert", "local_tokens_per_expert")}}


def _bind_prepared_routes(kernel, stages):
    # Rebind each child consuming a histogram. The alignment helpers use
    # global counts, while the two GEMMs also carry the local partition.
    routing = {name: kernel.attributes[name] for name in ("tokens_per_expert", "local_tokens_per_expert")}

    def bind(child):
        if "tokens_per_expert" not in child.attributes:
            return child
        updates = {name: count for name, count in routing.items() if name in child.attributes}
        return dataclasses.replace(child, attributes={**child.attributes, **updates})

    return tuple((role, bind(child)) for role, child in stages)


def _prepared_expert_recipe(kernel, hardware):
    """Bind physical children only, including the complete ordered routing.

    The prepared work owner checks the hardware configuration at plan entry.
    Never retain child predictions, explicit operand bindings or observers.
    """
    from astermind.engine.compute.uni3sim.src.kernel import fused_moe_physical_specs as physical
    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import (
        _has_prepared_bf16_expert_reference, select_prepared_bf16_expert_stages as select)
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.fused_moe_tiling import prepared_expert_recipe_sources
    from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import prepared_work_key

    provider = prepared_expert_recipe_sources(hardware)
    if provider is None:
        return select(kernel, hardware)
    functions, configs, registers = provider
    selectors = (*functions, select, _has_prepared_bf16_expert_reference,
                 physical.build_fused_moe_physical_specs,
                 physical.bind_unmasked_expert_sum,
                 physical.select_fused_moe_recipe, physical.select_fused_moe_cast_roles,
                 physical.select_fused_moe_reduce_work_fractions, physical.select_launch_config)
    if not all(type(fn) is FunctionType for fn in selectors):
        return select(kernel, hardware)
    signature = tuple((fn, fn.__code__) for fn in selectors)
    recipe = signature, configs, registers
    slot = prepared_work_key(kernel, hardware, recipe)
    if slot is None:
        return select(kernel, hardware)
    table, key = slot
    if key in table:
        table.move_to_end(key)
        return table[key]
    # Only the source-owned aligned selector has this projection. For a
    # replacement provider retain its full input and execute it on a miss.
    layout = None
    if (all(type(fn.__module__) is str and fn.__module__.startswith("astermind.engine.compute.uni3sim.src.kernel.") for fn in selectors)
            and _has_prepared_bf16_expert_reference(kernel, hardware)):
        from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import source_snapshot
        layout = _prepared_expert_layout, recipe, source_snapshot(_prepared_expert_layout(kernel))
    if layout is not None and layout in table:
        table.move_to_end(layout)
        stages = _bind_prepared_routes(kernel, table[layout])
    else:
        stages = select(kernel, hardware)
        if layout is not None and stages:
            table.remember(layout, stages)
    if stages:
        table.remember(key, stages)
    return stages


def _prepared_ep_reference_prediction(kernel, hardware, method):
    """Price the declared mathematical aggregate through a scoped source recipe.

    Prepared probabilities/IDs already exist. The wrapper remains one
    analytical call; its source stages use the shared public predictors.
    This does not certify a native provider or synthesize routing state.
    """
    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import Unsupported
    from astermind.engine.compute.uni3sim.src.kernel.kernel_base import _COMPUTE_MODEL, predict
    from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import current_stage_predictions, source_snapshot
    specs = _prepared_expert_recipe(kernel, hardware)
    if not specs:
        return None
    # Identical helper stages can occur on several expert ranks. Select
    # from each rank's real routing first. Only exact physical calls share
    # a price, and their roles remain separate in every aggregate.
    pricing = _COMPUTE_MODEL.get() if method == "two_step" else method
    prices = current_stage_predictions(kernel, hardware, pricing)
    parts = []
    for role, spec in specs:
        if prices is not None:
            key = source_snapshot(spec)
            if key in prices:
                parts.append((role, prices[key]))
                continue
        try:
            prediction = predict(spec, hardware, method, location=f"kernel/{role}")
        except Unsupported as error:
            progress = {"completed": len(parts), "unchecked": len(specs) - len(parts) - 1}
            raise error.at(error.location, plan_progress=progress) from error
        if prices is not None:
            prices[key] = prediction
        parts.append((role, prediction))
    names = tuple(name for name, _ in parts)
    seconds = {name: value.t_total_s for name, value in parts}
    limitations = tuple(dict.fromkeys(item for _, value in parts
        if value.diagnostics is not None for item in value.diagnostics.limitations)) + (
        "moe_prepared_BF16_source_recipe_is_an_analytical_reference_not_provider_attestation",
        "moe_prepared_stage_predictions_are_serial_inside_one_mathematical_aggregate",
        "moe_prepared_external_router_is_retained_outside_this_prepared_recipe")
    return dataclasses.replace(prediction_from_ns(math.fsum(seconds.values()) * 1e9, "prepared_expert_reference"),
        t_per_group=seconds, t_per_resource=seconds, bottleneck_group=max(seconds, key=seconds.__getitem__),
        diagnostics=PredictionDiagnostics(compute_time_s={}, memory=(), memory_access_classes=(), memory_arbitration=(),
            pipeline=None, critical_path=names, support_level="partial", limitations=limitations))


def _grouped_matmul_phase_ledger(
        inp: PredictionInput, *,
        memory_paths: Optional[Tuple[MemoryPathDemand, ...]] = None,
        compute_demands: Optional[Tuple[ComputeDemand, ...]] = None,
        matrix_preparation_issue_operations: float = 0.0,
        output_conversion_issue_operations: float = 0.0,
        fp8_scale_accumulation_operations: float | None = None,
        ) -> AnalyticalPhaseLedger:
    """Build the hardware-neutral grouped-projection semantic ledger.

    All three accelerators expose the same operand ingress, matrix multiply,
    and output-writeback semantics.  Their resource services and the amount
    of source ordering available differ, but they no longer choose different
    workload representations merely because of the hardware backend.
    """

    if inp.phase_ledger is not None:
        raise ValueError("FUSED_MOE phase ledger must be attached exactly once")
    if memory_paths is None:
        memory_paths = inp.memory_paths
    if compute_demands is None:
        compute_demands = inp.compute_demands
    return _grouped_matmul_phase_ledger_from_demands(
        memory_paths, compute_demands,
        matrix_preparation_issue_operations=matrix_preparation_issue_operations,
        output_conversion_issue_operations=output_conversion_issue_operations,
        fp8_scale_accumulation_operations=fp8_scale_accumulation_operations)


def _grouped_matmul_phase_ledger_from_demands(
        memory_paths: Tuple[MemoryPathDemand, ...],
        compute_demands: Tuple[ComputeDemand, ...], *,
        matrix_preparation_issue_operations: float = 0.0,
        output_conversion_issue_operations: float = 0.0,
        fp8_scale_accumulation_operations: float | None = None,
        ) -> AnalyticalPhaseLedger:
    """Build the shared projection ledger from completed resource demands."""

    if not isinstance(memory_paths, tuple):
        raise TypeError("FUSED_MOE phase-ledger memory paths must be a tuple")
    if not isinstance(compute_demands, tuple):
        raise TypeError("FUSED_MOE phase-ledger compute demands must be a tuple")
    preparation_work = matrix_preparation_issue_operations
    if (isinstance(preparation_work, bool) or not isinstance(preparation_work, (int, float))
            or not math.isfinite(preparation_work) or preparation_work < 0):
        raise ValueError("matrix preparation ledger requires finite nonnegative work")
    conversion_work = output_conversion_issue_operations
    if (isinstance(conversion_work, bool) or not isinstance(conversion_work, (int, float))
            or not math.isfinite(conversion_work) or conversion_work < 0):
        raise ValueError("output conversion ledger requires finite nonnegative work")
    issue_work = math.fsum(d.operations for d in compute_demands
        if d.resource_role == "warp_issue")
    if preparation_work + conversion_work > issue_work:
        raise ValueError("matrix preparation and output conversion exceed conserved issue work")
    read_paths = tuple(
        path for path in memory_paths if path.access_kind == "read")
    write_paths = tuple(
        path for path in memory_paths if path.access_kind == "write")
    def memory_demands(paths):
        return tuple(
            PhaseMemoryDemand(
                path_name=path.name,
                resource_role=node.resource_role,
                bytes=node.bytes,
            )
            for path in paths
            for node in path.nodes
        )

    routing_paths = tuple(path for path in read_paths if path.name == "routing_control_read")
    if len(routing_paths) > 1:
        raise ValueError("FUSED_MOE grouped projection has duplicate routing-control paths")
    controls = (AnalyticalPhase("routing_control_read", (), (),
        memory_demands(routing_paths)),) if routing_paths else ()
    if not write_paths:
        if not compute_demands and routing_paths and routing_paths == memory_paths:
            return AnalyticalPhaseLedger(phases=(dataclasses.replace(controls[0], completion_barrier=True),))
        raise ValueError("FUSED_MOE grouped projection requires a write path")
    if not compute_demands:
        if read_paths != routing_paths:
            raise ValueError(
                "FUSED_MOE grouped projection without matrix work cannot "
                "retain operand reads")
        # An expert-parallel rank with no local route still publishes the
        # source-defined zero-filled foreign rows for the later cross-rank
        # reduction. Preserve the control dependency when IDs are explicit.
        return AnalyticalPhaseLedger(
            phases=controls + (AnalyticalPhase(
                name="foreign_route_zero_writeback",
                predecessors=tuple(phase.name for phase in controls),
                compute_demands=(),
                memory_demands=memory_demands(write_paths),
                completion_barrier=True,
            ),),
        )
    routed_weight_paths = tuple(
        path for path in read_paths if path.name == "routed_weight_read")
    if len(routed_weight_paths) > 1:
        raise ValueError(
            "FUSED_MOE grouped projection has duplicate routed-weight paths")
    ingress_read_paths = tuple(
        path for path in read_paths if path.name not in ("routed_weight_read", "routing_control_read"))
    if not ingress_read_paths:
        raise ValueError("FUSED_MOE grouped projection requires operand reads")

    operation_by_resource = {
        "compute_tensor": "grouped_matrix_multiply",
        "compute_fma": "finite_group_scan_control",
        "compute_alu": "routed_weight_scale",
        "warp_issue": "conservative_entry_startup_issue",
    }
    if any(
            demand.resource_role not in operation_by_resource
            for demand in compute_demands):
        raise ValueError(
            "FUSED_MOE grouped projection has an unknown compute role")
    phase_compute_demands = tuple(
        PhaseComputeDemand(
            resource_role=demand.resource_role,
            operation=operation_by_resource[demand.resource_role],
            operations=demand.operations,
        )
        for demand in compute_demands
    )
    control_demands = tuple(
        demand for demand in phase_compute_demands
        if demand.resource_role == "compute_fma")
    routed_weight_scale_demands = tuple(
        demand for demand in phase_compute_demands
        if demand.resource_role == "compute_alu")
    matrix_demands = tuple(
        demand for demand in phase_compute_demands
        if demand.resource_role == "compute_tensor")
    if fp8_scale_accumulation_operations is not None:
        scalar_work = math.fsum(d.operations for d in control_demands)
        scale_work = fp8_scale_accumulation_operations
        if not 0 < scale_work <= scalar_work or routed_weight_scale_demands:
            raise ValueError("FP8 projection must conserve block-scale and router FP32 multiply work")
        control_demands = ()
        matrix_demands += (PhaseComputeDemand("compute_fma", "block_scaled_dot_accumulation", scale_work),)
        routed_weight_scale_demands = ((PhaseComputeDemand("compute_fma", "routed_weight_scale",
            scalar_work - scale_work),) if scalar_work > scale_work else ())
    startup_demands = tuple(
        dataclasses.replace(demand,
            operations=demand.operations-preparation_work-conversion_work)
        for demand in phase_compute_demands
        if demand.resource_role == "warp_issue"
        and demand.operations > preparation_work + conversion_work)
    preparation_demands = ((PhaseComputeDemand(
        resource_role="warp_issue", operation="conservative_matrix_preparation_issue",
        operations=preparation_work),) if preparation_work else ())
    conversion_demands = ((PhaseComputeDemand(
        resource_role="warp_issue", operation="packed_output_BF16_conversion",
        operations=conversion_work),) if conversion_work else ())
    if not matrix_demands:
        raise ValueError(
            "FUSED_MOE grouped projection requires Tensor matrix work")
    if routed_weight_scale_demands and len(routed_weight_paths) != 1:
        raise ValueError(
            "FUSED_MOE routed-weight scale requires one post-matmul "
            "routed-weight read")
    if not routed_weight_scale_demands and routed_weight_paths:
        raise ValueError(
            "FUSED_MOE routed-weight read requires routed-weight scale work")
    control_phase = (
        (AnalyticalPhase(
            name="group_list_scan",
            predecessors=(),
            compute_demands=control_demands,
            memory_demands=(),
        ),)
        if control_demands else ())
    control_phase += controls
    ingress_predecessors = tuple(phase.name for phase in control_phase)
    startup_phase = (
        (AnalyticalPhase(
            name="source_entry_issue",
            predecessors=ingress_predecessors,
            compute_demands=startup_demands,
            memory_demands=(),
        ),) if startup_demands else ())
    if startup_demands:
        ingress_predecessors = ("source_entry_issue",)
    preparation_phase = ((AnalyticalPhase(
        name="matrix_preparation_issue", predecessors=("operand_ingress",),
        compute_demands=preparation_demands, memory_demands=()),)
        if preparation_demands else ())
    routed_weight_read_phase = (
        (AnalyticalPhase(
            name="routed_weight_read",
            predecessors=("matrix_multiply",),
            compute_demands=(),
            memory_demands=memory_demands(routed_weight_paths),
        ),)
        if routed_weight_paths else ())
    scale_phase = (
        (AnalyticalPhase(
            name="routed_weight_scale",
            predecessors=("routed_weight_read",),
            compute_demands=routed_weight_scale_demands,
            memory_demands=(),
        ),)
        if routed_weight_scale_demands else ())
    output_predecessor = (
        "routed_weight_scale" if routed_weight_scale_demands else
        "output_conversion" if conversion_demands else "matrix_multiply")
    conversion_phase = ((AnalyticalPhase(
        name="output_conversion", predecessors=("matrix_multiply",),
        compute_demands=conversion_demands, memory_demands=()),)
        if conversion_demands else ())
    return AnalyticalPhaseLedger(
        phases=control_phase + startup_phase + (
            AnalyticalPhase(
                name="operand_ingress",
                predecessors=ingress_predecessors,
                compute_demands=(),
                memory_demands=memory_demands(ingress_read_paths),
            ),
        ) + preparation_phase + (AnalyticalPhase(
                name="matrix_multiply",
                predecessors=(("matrix_preparation_issue",)
                    if preparation_demands else ("operand_ingress",)),
                compute_demands=matrix_demands,
                memory_demands=(),
            ),
        ) + routed_weight_read_phase + scale_phase + conversion_phase + (
            AnalyticalPhase(
                name="output_writeback",
                predecessors=(output_predecessor,),
                compute_demands=(),
                memory_demands=memory_demands(write_paths),
                completion_barrier=True,
            ),
        ),
    )




def _cann_grouped_matmul_analytical_input(
        kernel: KernelSpec, hardware, *,
        demand_per_resource: dict, eta: float, wave_efficiency: float,
        active_units: int, include_dispatch_overhead: bool,
        limitations: Tuple[str, ...], traffic: _CannGroupedMatmulTraffic,
        work: _CannGroupedMatmulWork,
        residency: _CannGroupedOperandResidency,
        attach_pipeline: bool = True) -> PredictionInput:
    """Construct CANN's final grouped-projection envelope in one pass.

    The aggregate AIC input, path split, typed operand annotation and
    analytical envelope are all immutable descriptions of one source-defined
    launch.  Materializing their final form directly avoids validating the
    three intermediate descriptions that never reach the formula.
    """

    if hardware.kernel_memory_model != "npu_tile":
        raise ValueError("CANN grouped analytical input requires npu_tile")
    if not hardware.aic_aiv_separated:
        raise ValueError(
            "CANN grouped analytical input requires separated AIC/AIV")
    if not isinstance(limitations, tuple):
        raise TypeError("CANN grouped analytical limitations must be a tuple")
    final_demand = dict(demand_per_resource)
    for role in ("l1_cache", "smem", "xbar"):
        final_demand[role] = 0.0
    tensor_operations = float(final_demand["compute_tensor"])
    if tensor_operations <= 0:
        raise ValueError("CANN grouped analytical input requires Tensor work")
    source = MemorySourceDemand(
        active_units=active_units,
        producers_per_unit=1.0,
        independent_requests_per_producer=None,
        frontend_rate_per_unit_s=None,
    )
    paths = (
        MemoryPathDemand(
            name="mte2_read",
            access_kind="read",
            initial_transactions=None,
            nodes=(MemoryNodeDemand(
                resource_role="l2_cache",
                transactions=None,
                bytes=traffic.l2_read_bytes,
                transaction_bytes=None,
            ),),
            source=source,
        ),
        MemoryPathDemand(
            name="operand_dram_read",
            access_kind="read",
            initial_transactions=None,
            nodes=(MemoryNodeDemand(
                resource_role="dram",
                transactions=None,
                bytes=traffic.dram_read_bytes,
                transaction_bytes=None,
            ),),
            source=source,
        ),
        MemoryPathDemand(
            name="aic_output_l2_write",
            access_kind="write",
            initial_transactions=None,
            nodes=(
                MemoryNodeDemand(
                    resource_role="l2_cache",
                    transactions=None,
                    bytes=traffic.output_l2_write_bytes,
                    transaction_bytes=None,
                ),
                MemoryNodeDemand(
                    resource_role="dram",
                    transactions=None,
                    bytes=traffic.dram_write_bytes,
                    transaction_bytes=None,
                ),
            ),
            source=source,
        ),
    )
    # Both the access classes and the execution envelope refer to the
    # same descriptors selected for this physical invocation.
    services = _cann_grouped_operand_services(kernel, hardware)
    paths = _cann_grouped_operand_service_paths_from_paths(paths, residency, services)
    compute_demands = [ComputeDemand(
        resource_role="compute_tensor",
        operations=tensor_operations,
        shape_efficiency=1.0,
        schedule_efficiency=1.0,
    )]
    scans = hardware.resource_by_role("compute_fma").exact_request_services
    scan_supported = _cann_has_group_scan(scans, work.expert_group_count)
    if scan_supported:
        scan_request = ComputeExactRequestDemand(
            service=_CANN_GROUP_SCAN,
            request_sizes_by_worker=tuple(
                (work.expert_group_count,)
                for _ in range(work.worker_count)),
        )
        scan_operations = scan_request.operations
        final_demand["compute_fma"] = scan_operations
        compute_demands.append(ComputeDemand(
            resource_role="compute_fma",
            operations=scan_operations,
            shape_efficiency=1.0,
            schedule_efficiency=1.0,
            exact_request_demands=(scan_request,),
        ))
    compute_demands = tuple(compute_demands)
    phase_ledger = (
        _grouped_matmul_phase_ledger_from_demands(paths, compute_demands)
        if attach_pipeline else None)
    pipeline_plan = (
        _cann_grouped_matmul_envelope_demand(kernel, work, residency)
        if attach_pipeline else None)
    analytical_limitations = (
        ("cann_grouped_matmul_uses_tile_class_analytical_envelope",)
        if pipeline_plan is not None else
        ("cann_grouped_matmul_tile_class_service_unavailable",))
    if not scan_supported:
        analytical_limitations += (
            "cann_grouped_matmul_finite_group_scan_service_unavailable",)
    resource_input = PredictionInput(
        demand_per_resource=final_demand,
        eta=eta,
        wave_efficiency=wave_efficiency,
        active_units=active_units,
        sm_freq_hz=hardware.nominal_sm_freq_hz,
        dram_freq_hz=hardware.nominal_dram_freq_hz,
        grid_size=kernel.launch.grid_size,
        work_blocks=kernel.launch.grid_size,
        block_size=kernel.launch.block_size,
        launch_grid=kernel.launch.grid,
        launch_block=kernel.launch.block,
        variant=kernel.variant,
        mem_model="npu_tile",
        compute_demands=compute_demands,
        memory_paths=paths,
        pipeline_plan=pipeline_plan,
        launch_task_kind="aic",
        dram_capacity_multiplier=hardware.dram_protocol_efficiency_l1cached,
        include_dispatch_overhead=include_dispatch_overhead,
        support_level=("partial" if pipeline_plan is not None
                       else "aggregate_only"),
        limitations=limitations + analytical_limitations,
        phase_ledger=phase_ledger,
    )
    return resource_input




def _grouped_memory_path(original, name, access_kind, l2_bytes, dram_bytes):
    transaction_bytes_by_role = {
        node.resource_role: node.transaction_bytes
        for node in original.nodes}

    if l2_bytes <= 0:
        raise ValueError(
            f"GPU grouped-GEMM {name} requires positive L2 traffic")
    if dram_bytes < 0 or dram_bytes > l2_bytes:
        raise ValueError(
            f"GPU grouped-GEMM {name} has invalid DRAM traffic")
    l2_transaction_bytes = transaction_bytes_by_role["l2_cache"]
    dram_transaction_bytes = transaction_bytes_by_role["dram"]
    if l2_transaction_bytes is None or dram_transaction_bytes is None:
        raise ValueError(
            "GPU grouped-GEMM paths require resolved transactions")
    nodes = [MemoryNodeDemand(
        resource_role="l2_cache",
        transactions=l2_bytes / l2_transaction_bytes,
        bytes=l2_bytes,
        transaction_bytes=l2_transaction_bytes,
    )]
    if dram_bytes > 0:
        nodes.append(MemoryNodeDemand(
            resource_role="dram",
            transactions=dram_bytes / dram_transaction_bytes,
            bytes=dram_bytes,
            transaction_bytes=dram_transaction_bytes,
        ))
    return MemoryPathDemand(
        name=name,
        access_kind=access_kind,
        initial_transactions=l2_bytes / l2_transaction_bytes,
        nodes=tuple(nodes),
        source=original.source,
        queues=original.queues,
    )


def _split_gpu_grouped_gemm_memory_paths(
        inp: PredictionInput,
        traffic: _GpuGroupedGemmTraffic) -> PredictionInput:
    """Keep operand, post-matmul router and output paths distinct."""

    if inp.mem_model != "gpu_mshr":
        raise ValueError("GPU grouped-GEMM paths require gpu_mshr memory")
    if len(inp.memory_paths) != 1:
        raise ValueError(
            "GPU grouped-GEMM path split requires one aggregate path")
    original = inp.memory_paths[0]
    if original.name != "global_memory" or original.access_kind != "read":
        raise ValueError(
            "GPU grouped-GEMM path split requires the global memory path")
    if original.access_class_demands:
        raise ValueError(
            "GPU grouped-GEMM aggregate path already has a typed service")
    original_by_role = {
        node.resource_role: node.bytes for node in original.nodes}
    expected_by_role = {
        "l2_cache": traffic.l2_total_bytes,
        "dram": traffic.dram_total_bytes,
    }
    if set(original_by_role) != set(expected_by_role) or any(
            not math.isclose(
                original_by_role[role], expected,
                rel_tol=1e-12, abs_tol=1e-6)
            for role, expected in expected_by_role.items()):
        raise ValueError(
            "GPU grouped-GEMM aggregate path does not conserve traffic")

    paths = []
    for name, access_kind, l2_bytes, dram_bytes in (
        (
            "activation_read", "read",
            traffic.activation_l2_read_bytes,
            traffic.activation_dram_read_bytes,
        ),
        (
            "weight_read", "read",
            traffic.weight_l2_read_bytes,
            traffic.weight_dram_read_bytes,
        ),
        (
            "routed_weight_read", "read",
            traffic.routed_weight_l2_read_bytes,
            traffic.routed_weight_dram_read_bytes,
        ),
        (
            "output_write", "write",
            traffic.output_l2_write_bytes,
            traffic.output_dram_write_bytes,
        ),
    ):
        if l2_bytes > 0:
            paths.append(_grouped_memory_path(
                original, name, access_kind, l2_bytes, dram_bytes))
    if not paths:
        raise ValueError(
            "GPU grouped-GEMM requires at least one nonzero memory path")
    return dataclasses.replace(inp, memory_paths=tuple(paths))


def _matches_w2_clock_launch(kernel, source):
    if (kernel.dtype != source["dtype"]
            or kernel.variant != source["variant"]
            or kernel.launch.algorithm != source["algorithm"]
            or kernel.launch.block_size != source["threads_per_cta"]
            or not source["grid_min"] <= kernel.launch.grid_size
            <= source["grid_max"]
            or _tile(kernel) != (
                source["tile_m"], source["tile_n"], source["tile_k"])):
        return False
    if any(kernel.shape[name] != source[name] for name in (
            "experts", "hidden", "intermediate")):
        return False
    params = kernel.launch.parameters
    required = ("group_size_m", "dynamic_shared_memory_bytes")
    if (not set(required).issubset(params)
            or any(params[name] != source[name] for name in required)):
        return False
    if kernel.shape["intermediate"] // source["tile_k"] != 12:
        raise ValueError("H200 W2 clock scope disagrees with K rounds")
    return True


def _apply_h200_fused_moe_w2_active_sm_clock(
        inp: PredictionInput, kernel: KernelSpec, hardware) -> PredictionInput:
    """Use the independent active clock only for its source launch domain."""

    clock = hardware.h200_fused_moe_w2_active_sm_clock
    if clock is None or not _matches_w2_clock_launch(kernel, clock["source_launch"]):
        return inp
    return dataclasses.replace(
        inp,
        sm_freq_hz=clock["sm_clock_hz"],
        limitations=(*inp.limitations,
                     "h200_modal_w2_active_sm_clock_provisional",
                     "h200_w2_probe_register_routing_output_difference"),
    )


def _uses_metax_bm32_mma(kernel, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import metax_bm32_mma_selection

    occupancy = metax_bm32_mma_selection()
    if kernel.dtype != "bf16":
        return False
    if kernel.launch.algorithm not in {
            "triton_fused_moe_w1", "triton_fused_moe_w2"}:
        return False
    if kernel.launch.block_size != occupancy["threads_per_cta"]:
        return False
    if kernel.launch.grid_size < hardware.num_compute_units:
        return False
    tiling = kernel.launch.tiling
    if tiling is None:
        raise ValueError("FUSED_MOE BM32 occupancy requires a tiled launch")
    if tuple(
            int(tiling.tile_shape[name]) for name in ("m", "n", "k")) != (
                occupancy["tile_m"], occupancy["tile_n"],
                occupancy["tile_k"]):
        return False
    dynamic_shared_parameter = "dynamic_shared_memory_bytes"
    if dynamic_shared_parameter not in kernel.launch.parameters:
        return False
    if kernel.launch.parameters[dynamic_shared_parameter] != occupancy[
            "dynamic_shared_memory_bytes"]:
        return False
    return any(_routing(kernel)[1])


def _apply_metax_bm32_fused_moe_mma_occupancy(
        inp: PredictionInput, kernel: KernelSpec, hardware) -> PredictionInput:
    """Apply the independent C500 BM32 Tensor occupancy mechanism.

    The source-resolved Triton configuration and compiler resource record
    close this to BM32/BN64/BK128, four wave64 threads, and a 48-KiB dynamic
    shared allocation.  That allocation admits one CTA/AP on C500, so the
    register-only BF16 MMA point at four resident waves and two accumulator
    chains is directly applicable.  No Serving or kernel duration selects
    this path.
    """

    occupancy = hardware.metax_fused_moe_bm32_bf16_mma_occupancy
    if occupancy is None or not _uses_metax_bm32_mma(kernel, hardware):
        return inp
    tensor_demands = tuple(
        demand for demand in inp.compute_demands
        if demand.resource_role == "compute_tensor")
    if len(tensor_demands) != 1:
        raise ValueError(
            "FUSED_MOE BM32 occupancy requires one Tensor compute demand")
    tensor = tensor_demands[0]
    efficiency = (
        occupancy["flops_per_ap_cycle"]
        / occupancy["architecture_peak_flops_per_ap_cycle"])
    if not 0.0 < efficiency <= 1.0:
        raise ValueError("FUSED_MOE BM32 MMA occupancy efficiency is invalid")
    adjusted = dataclasses.replace(
        tensor,
        schedule_efficiency=tensor.schedule_efficiency * efficiency,
    )
    return dataclasses.replace(
        inp,
        compute_demands=tuple(
            adjusted if demand is tensor else demand
            for demand in inp.compute_demands),
    )


def _undeclared_grouped_operand_tile_class(
        kernel: KernelSpec, hardware) -> bool:
    """Whether no declared grouped-operand service covers the tile class.

    Grouped-operand services are keyed by the launched Triton tile class
    (dtype, BM, BN, BK, GROUP_SIZE_M).  A launch whose tile class no declared
    service carries (e.g. a newer vLLM default configuration than the one a
    hardware's services were measured for) is outside every typed service's
    domain: it keeps the aggregate grouped-GEMM memory path together with
    its explicit ``moe_gather_service_class_not_separated`` limitation, the
    same contract as a masked-BK gather tail.  A launch whose tile class is
    declared but whose routing topology has no exact service remains a
    contract error.
    """

    tile_m, tile_n, tile_k = _tile(kernel)
    group_size_m = int(kernel.launch.parameters["group_size_m"])
    launch_class = (kernel.dtype, tile_m, tile_n, tile_k, group_size_m)
    declared_classes = {
        (service.signature.dtype, service.signature.tile_m,
         service.signature.tile_n, service.signature.tile_k,
         service.signature.group_size_m)
        for service in hardware.memory_access_class_services
        if service.signature.operand_role is not None
    }
    return launch_class not in declared_classes


_native_has_memory_access_class_service = HWSpec.has_memory_access_class_service


def _gpu_indirect_gather_service(kernel, hardware):
    tile_m, _, tile_k = _tile(kernel)
    service_name = "indirect_row_gather"
    signature = MemoryAccessClassSignature(
        access_class=service_name,
        dtype=kernel.dtype,
        tile_m=tile_m,
        tile_k=tile_k,
        # Measured services are keyed by their BF16 tile class.
        logical_row_bytes=tile_k * int(kernel.shape["dtype_bytes"]),
    )
    matching_services = tuple(
        service for service in hardware.memory_access_class_services
        if service.service == service_name
        and service.access_kind == "read"
        and service.ingress_resource_role == "l2_cache"
        and service.signature == signature)
    if len(matching_services) > 1:
        raise ValueError(
            "FUSED_MOE indirect gather repeats an exact hardware "
            "signature")
    return matching_services[0] if matching_services else None


def _attach_gpu_gather_service(
        inp: PredictionInput, kernel: KernelSpec, hardware,
        *, traffic: _GpuGroupedGemmTraffic, routed_rows: float,
        projection_k: int, projection_n: int,
        element_bytes: int, nvidia_source_depth_service) -> PredictionInput:
    """Annotate exact grouped-operand services when hardware provides them."""

    # A800 and C500 select their own exact source service/signature below,
    # then share the immutable typed-memory contract binder.  Only the
    # source-conserved byte count remains dynamic for each prediction.
    MemoryAccessClassDemand = bind_memory_access_class_template

    metax_pipeline_service = _metax_multi_tile_operand_pipeline_service(
        kernel, hardware)
    if metax_pipeline_service is not None:
        combined_service = metax_pipeline_service
    elif nvidia_source_depth_service is not None:
        combined_service = nvidia_source_depth_service
    else:
        combined_service = _gpu_exact_grouped_operand_service(
            kernel, hardware)
    split_services = (
        None if nvidia_source_depth_service is not None
        else _gpu_split_operand_services(kernel, hardware))
    full_group_services = (
        {} if nvidia_source_depth_service is not None
        else _gpu_full_group_operand_services(kernel, hardware))
    has_service = hardware.has_memory_access_class_service
    if (type(hardware) is HWSpec
            and type(has_service) is MethodType
            and has_service.__func__ is _native_has_memory_access_class_service
            and has_service.__self__ is hardware
            and type(hardware.memory_access_class_services) is tuple
            and all(type(item) is MemoryAccessClassService
                and type(item.service) is str
                for item in hardware.memory_access_class_services)):
        # These queries are nonempty source constants. The native method
        # scans the same immutable records for every name; index them once
        # for this construction only. Rebuild after any HWSpec mutation.
        service_names = frozenset(
            item.service for item in hardware.memory_access_class_services)
        has_service = service_names.__contains__
    declared_grouped_service = any(
        has_service(service)
        for service in (
            _GROUPED_OPERAND_SERVICE,
            _GROUPED_OPERAND_PIPELINE_SERVICE,
            _GROUPED_WEIGHT_OVERLAPPED_DRAM_MISS_SERVICE,
            _NVIDIA_EIGHT_EXPERT_68_ACTIVE_72_MAX_W1_SERVICE,
            _NVIDIA_EIGHT_EXPERT_132_ACTIVE_136_MAX_W1_SERVICE,
            _NVIDIA_E512_DEEP_W2_SERVICE,
            _NVIDIA_E128_DEEP_W2_SERVICE,
            *_NVIDIA_E128_H2048_8250_ACTIVE_8318_MAX_SERVICE_BY_VARIANT.values(),
            _NVIDIA_E8_H6144_DEEP_W2_SERVICE,
            _NVIDIA_E8_H6144_DEEP_W1_SERVICE,
            _NVIDIA_E8_H4096_515_ACTIVE_520_MAX_W2_SERVICE,
            _NVIDIA_E8_H4096_1027_ACTIVE_1032_MAX_W2_SERVICE,
            _NVIDIA_E512_H4096_DEEP_W1_SERVICE,
            _NVIDIA_DEEP_H2880_W1_W2_SERVICE,
            _NVIDIA_BM16_H2880_31_ACTIVE_SERVICE,
            _NVIDIA_BM16_H2880_53_ACTIVE_SERVICE,
            _NVIDIA_BM16_E128_88_ACTIVE_128_MAX_W1_SERVICE,
            _NVIDIA_BM16_E128_88_ACTIVE_128_MAX_W2_SERVICE,
            _NVIDIA_BM16_E256_16_ACTIVE_241_MAX_W2_SERVICE,
            _NVIDIA_BM16_E512_20_ACTIVE_482_MAX_W2_SERVICE,
            _METAX_GROUPED_OPERAND_LONG_K_SERVICE,
            _METAX_GROUPED_OPERAND_WIDE_N_SERVICE,
            _METAX_GLOBAL_DEEP_OPERAND_LONG_K_SERVICE,
            _METAX_GLOBAL_LARGE_OPERAND_WIDE_N_SERVICE,
            _METAX_LONG_LIFETIME_OPERAND_LONG_K_SERVICE,
            _METAX_LONG_LIFETIME_OPERAND_WIDE_N_SERVICE,
            _METAX_REPEATED_OPERAND_DEEP_K_SERVICE,
            _METAX_REPEATED_OPERAND_WIDE_N_SERVICE,
            _METAX_REPEATED_OPERAND_BALANCED_N_SERVICE,
            _METAX_REPEATED_OPERAND_MID_LONG_K_SERVICE,
            _METAX_REPEATED_OPERAND_MID_WIDE_N_SERVICE,
            _METAX_SINGLE_TILE_OPERAND_LONG_K_SERVICE,
            _METAX_SINGLE_TILE_OPERAND_WIDE_N_SERVICE,
            _METAX_EIGHT_EXPERT_EIGHT_ACTIVE_TWELVE_MAX_W2_SERVICE,
            _METAX_EIGHT_EXPERT_SINGLE_TILE_LARGE_W1_SERVICE,
            _METAX_EIGHT_EXPERT_SINGLE_TILE_LARGE_W2_SERVICE,
            _METAX_EIGHT_EXPERT_SMALL_SINGLE_TILE_W1_SERVICE,
            _METAX_EIGHT_EXPERT_SMALL_SINGLE_TILE_W2_SERVICE,
            _METAX_EIGHT_EXPERT_STEADY_WIDE_N_SERVICE,
            _METAX_EIGHT_EXPERT_STEADY_K192_N512_W1_SERVICE,
            _METAX_E256_LONG_LIFETIME_LONG_K_SERVICE,
            _METAX_E256_LONG_LIFETIME_WIDE_N_SERVICE,
            _METAX_E512_DENSE_TEN_TO_ELEVEN_TILE_W1_SERVICE,
            _METAX_E512_DENSE_TEN_TO_ELEVEN_TILE_W2_SERVICE,
            _METAX_E512_DENSE_LARGE_W2_SERVICE,
            _METAX_E128_LONG_LIFETIME_W1_SERVICE,
            _METAX_E128_LONG_LIFETIME_W2_SERVICE,
            _METAX_E128_DEEP_W2_SERVICE,
            _METAX_E128_EIGHT_TILE_W1_SERVICE,
            _METAX_E128_EIGHT_TILE_W2_SERVICE,
            _METAX_E128_TOPK16_EIGHT_TILE_W1_SERVICE,
            _METAX_E128_EIGHT_TILE_WIDE_N_W2_SERVICE,
            _METAX_EIGHT_EXPERT_TWELVE_TILE_W2_SERVICE,
            _METAX_EIGHT_EXPERT_TWELVE_TILE_K128_N448_W1_SERVICE,
            _METAX_EIGHT_EXPERT_TWELVE_TILE_K192_N512_W1_SERVICE,
            _METAX_EIGHT_EXPERT_TWENTY_ONE_TILE_W1_SERVICE,
            _METAX_EIGHT_EXPERT_TWENTY_ONE_TILE_W2_SERVICE,
            _METAX_E128_SPARSE_TWO_TILE_W1_SERVICE,
            _METAX_E128_SPARSE_TWO_TILE_W2_SERVICE,
            _METAX_E128_SINGLE_TILE_W1_SERVICE,
            _METAX_E128_SINGLE_TILE_W2_SERVICE,
            _METAX_E128_SINGLE_TILE_MID_W1_SERVICE,
            _METAX_E128_SINGLE_TILE_MID_W2_SERVICE,
            _METAX_E128_SINGLE_TILE_LARGE_W1_SERVICE,
            _METAX_E128_SINGLE_TILE_LARGE_W2_SERVICE,
            _METAX_E128_UPPER_TWO_TILE_W1_SERVICE,
            _METAX_E128_UPPER_TWO_TILE_W2_SERVICE,
            _METAX_E128_TOPK8_128_ACTIVE_190_MAX_W1_SERVICE,
            _METAX_E128_TOPK16_128_ACTIVE_190_MAX_W1_SERVICE,
            _METAX_E128_128_ACTIVE_190_MAX_W2_SERVICE,
            _METAX_E256_EIGHT_TILE_LONG_K_SERVICE,
            _METAX_E256_EIGHT_TILE_WIDE_N_SERVICE,
            _METAX_E256_EIGHT_TILE_MID_W1_SERVICE,
            _METAX_E256_EIGHT_TILE_MID_W2_SERVICE,
            _METAX_E256_FOUR_TILE_LONG_K_SERVICE,
            _METAX_E256_FOUR_TILE_WIDE_N_SERVICE,
            _METAX_E256_FOUR_TILE_MID_LONG_K_SERVICE,
            _METAX_E256_FOUR_TILE_MID_WIDE_N_SERVICE,
            _METAX_E128_FOUR_TILE_W1_SERVICE,
            _METAX_E128_FOUR_TILE_W2_SERVICE,
            _METAX_E128_REPEATED_SOURCE_TOPK8_W1_SERVICE,
            _METAX_E128_REPEATED_SOURCE_TOPK16_W1_SERVICE,
            _METAX_E128_REPEATED_K24_N32_W2_SERVICE,
            _METAX_E256_UPPER_TWO_TILE_LONG_K_SERVICE,
            _METAX_E256_UPPER_TWO_TILE_WIDE_N_SERVICE,
            _METAX_E256_SINGLE_TILE_W1_SERVICE,
            _METAX_E256_SINGLE_TILE_W2_SERVICE,
            _METAX_E256_SINGLE_TILE_MID_DEEP_W1_SERVICE,
            _METAX_E256_SINGLE_TILE_MID_DEEP_W2_SERVICE,
            _METAX_E256_SINGLE_TILE_LARGE_W1_SERVICE,
            _METAX_E256_SINGLE_TILE_LARGE_W2_SERVICE,
            _METAX_E256_SINGLE_TILE_LARGE_DEEP_W1_SERVICE,
            _METAX_E256_SINGLE_TILE_LARGE_DEEP_W2_SERVICE,
            _METAX_BM16_E512_ALL_ACTIVE_SHORT_QUEUE_W1_SERVICE,
            _METAX_BM16_E512_ALL_ACTIVE_SHORT_QUEUE_W2_SERVICE,
            _METAX_BM64_E512_ALL_ACTIVE_SINGLE_TILE_W1_SERVICE,
            _METAX_BM64_E512_ALL_ACTIVE_SINGLE_TILE_W2_SERVICE,
            _METAX_BM16_ACTIVE_GRID_WIDE_N_SERVICE,
            _METAX_BM16_E256_SIXTEEN_ACTIVE_W2_SERVICE,
            _METAX_BM16_SPARSE_PADDED_W2_SERVICE,
            _METAX_BM16_E512_SPARSE_PADDED_W2_SERVICE,
            _METAX_BM16_E512_FORTY_ACTIVE_W2_SERVICE,
            _METAX_BM16_E256_SPARSE_COLLIDING_W1_SERVICE,
            _METAX_BM16_E256_SPARSE_COLLIDING_W2_SERVICE,
            _METAX_BM16_E256_106_ACTIVE_248_MAX_W1_SERVICE,
            _METAX_BM16_E256_106_ACTIVE_248_MAX_W2_SERVICE,
            _METAX_BM16_E128_TOPK16_152_MAX_W1_SERVICE,
            _METAX_BM16_E128_TOPK16_152_MAX_W2_SERVICE,
            _METAX_BM16_E128_TOPK16_64_MAX_W1_SERVICE,
            _METAX_BM16_E128_TOPK16_124_MAX_W2_SERVICE,
            _METAX_BM16_E128_TOPK16_128_MAX_W1_SERVICE,
            _METAX_BM16_E128_TOPK16_128_MAX_W2_SERVICE,
            _METAX_BM16_E128_TOPK16_136_MAX_W1_SERVICE,
            _METAX_BM16_E128_TOPK16_136_MAX_W2_SERVICE,
            _METAX_BM16_E128_TOPK16_184_MAX_W1_SERVICE,
            _METAX_BM16_E128_TOPK16_184_MAX_W2_SERVICE,
            _METAX_BM16_E128_TOPK16_248_MAX_W1_SERVICE,
            _METAX_BM16_E128_TOPK16_248_MAX_W2_SERVICE,
            _METAX_BM16_FOUR_ACTIVE_MID_K_W1_SERVICE,
            _METAX_BM16_FOUR_ACTIVE_MID_K_W2_SERVICE,
            _METAX_BM16_EIGHT_ACTIVE_MID_K_W2_SERVICE,
            _METAX_BM16_E32_SEVEN_ACTIVE_MID_K_W1_SERVICE,
            _METAX_BM16_E32_SEVEN_ACTIVE_MID_K_W2_SERVICE,
        ))
    grouped_service = (
        combined_service is not None or split_services is not None)
    legacy_service = has_service(
        "indirect_row_gather")
    metax_fallback_family = has_service(
        _METAX_GROUPED_OPERAND_LONG_K_SERVICE)
    if (declared_grouped_service and legacy_service
            and not metax_fallback_family):
        raise ValueError(
            "FUSED_MOE hardware cannot declare grouped and legacy gather "
            "services together")
    if combined_service is not None and split_services is not None:
        raise ValueError(
            "FUSED_MOE launch cannot select combined and split grouped "
            "operand services together")
    if full_group_services and split_services is None:
        raise ValueError(
            "FUSED_MOE full-group service requires the split operand pair")
    if (declared_grouped_service and not grouped_service
            and not (metax_fallback_family and legacy_service)):
        if _undeclared_grouped_operand_tile_class(kernel, hardware):
            if "moe_gather_service_class_not_separated" not in (
                    inp.limitations):
                raise ValueError(
                    "aggregate grouped FUSED_MOE path lost its explicit "
                    "service-class limitation")
            return inp
        raise ValueError(
            "grouped FUSED_MOE has no exact hardware signature family")
    if not declared_grouped_service and not legacy_service:
        return inp
    if inp.mem_model != "gpu_mshr":
        raise ValueError(
            "FUSED_MOE indirect-row gather requires gpu_mshr memory")
    if grouped_service:
        tile_m, tile_n, _ = _tile(kernel)
        activation_path, = tuple(
            path for path in inp.memory_paths
            if path.name == "activation_read")
        weight_path, = tuple(
            path for path in inp.memory_paths
            if path.name == "weight_read")
        output_path, = tuple(
            path for path in inp.memory_paths
            if path.name == "output_write")
        routed_weight_paths = tuple(
            path for path in inp.memory_paths
            if path.name == "routed_weight_read")
        if len(routed_weight_paths) > 1:
            raise ValueError(
                "FUSED_MOE grouped operands have duplicate routed-weight "
                "paths")
        if routed_weight_paths and routed_weight_paths[0].access_class_demands:
            raise ValueError(
                "FUSED_MOE routed-weight path already has a typed service")
        if (activation_path.access_class_demands
                or weight_path.access_class_demands):
            raise ValueError(
                "FUSED_MOE grouped operand paths already have a typed service")
        if (activation_path.source != weight_path.source
                or activation_path.queues != weight_path.queues):
            raise ValueError(
                "FUSED_MOE grouped operand paths must share source and queues")
        activation_nodes = {
            node.resource_role: node for node in activation_path.nodes}
        weight_nodes = {
            node.resource_role: node for node in weight_path.nodes}
        if set(activation_nodes) != set(weight_nodes):
            raise ValueError(
                "FUSED_MOE grouped operand paths must traverse the same nodes")
        operand_nodes = []
        for role in ("l2_cache", "dram"):
            if role not in activation_nodes:
                continue
            activation_node = activation_nodes[role]
            weight_node = weight_nodes[role]
            if activation_node.transaction_bytes != weight_node.transaction_bytes:
                raise ValueError(
                    "FUSED_MOE grouped operand paths disagree on transaction "
                    f"size for {role!r}")
            transaction_bytes = activation_node.transaction_bytes
            bytes_total = activation_node.bytes + weight_node.bytes
            operand_nodes.append(MemoryNodeDemand(
                resource_role=role,
                transactions=(
                    bytes_total / transaction_bytes
                    if transaction_bytes is not None else None),
                bytes=bytes_total,
                transaction_bytes=transaction_bytes,
            ))
        l2_transaction_bytes = activation_nodes["l2_cache"].transaction_bytes
        if l2_transaction_bytes is None:
            raise ValueError(
                "FUSED_MOE grouped operand service requires L2 transactions")
        operand_bytes = (
            traffic.activation_l2_read_bytes
            + traffic.weight_l2_read_bytes)
        if split_services is not None:
            l2_hit_bytes = (
                operand_bytes
                - traffic.activation_dram_read_bytes
                - traffic.weight_dram_read_bytes)
            if l2_hit_bytes < 0.0:
                raise ValueError(
                    "grouped FUSED_MOE operand L2-hit bytes cannot be "
                    "negative")
            full_group_hit_bytes_by_weight_streams = _full_group_hits(
                kernel, hardware, traffic, full_group_services)
            classified_group_hit_bytes = math.fsum(
                full_group_hit_bytes_by_weight_streams.values())
            if classified_group_hit_bytes > l2_hit_bytes + 1e-6:
                raise ValueError(
                    "grouped FUSED_MOE classified group hits exceed total "
                    "L2-hit operands")
            split_demands = [(
                _GROUPED_OPERAND_PIPELINE_SERVICE,
                max(0.0, l2_hit_bytes - classified_group_hit_bytes),
                split_services["combined"].signature,
            )]
            split_demands.extend(
                (
                    full_group_services[topology].service,
                    logical_bytes,
                    full_group_services[topology].signature,
                )
                for topology, logical_bytes in sorted(
                    full_group_hit_bytes_by_weight_streams.items(),
                    key=lambda item: str(item[0]))
            )
            split_demands.append((
                split_services["weight"].service,
                traffic.weight_dram_read_bytes,
                split_services["weight"].signature,
            ))
            access_class_demands = tuple(
                MemoryAccessClassDemand(
                    service=service,
                    ingress_resource_role="l2_cache",
                    logical_bytes=logical_bytes,
                    signature=signature,
                )
                for service, logical_bytes, signature in split_demands
                if logical_bytes > 0.0)
        elif nvidia_source_depth_service is not None:
            access_class_demands = (MemoryAccessClassDemand(
                service=nvidia_source_depth_service.service,
                ingress_resource_role="l2_cache",
                logical_bytes=operand_bytes,
                signature=nvidia_source_depth_service.signature,
                replaces_ingress_path_service=True,
            ),)
        elif metax_pipeline_service is not None:
            access_class_demands = (MemoryAccessClassDemand(
                service=metax_pipeline_service.service,
                ingress_resource_role="l2_cache",
                logical_bytes=operand_bytes,
                signature=metax_pipeline_service.signature,
            ),)
        else:
            services_by_active_rows = (
                _gpu_grouped_operand_service_by_active_rows(
                    kernel, hardware))
            service = services_by_active_rows[tile_m]
            if len(services_by_active_rows) == 1:
                access_class_demands = (MemoryAccessClassDemand(
                    service=_GROUPED_OPERAND_SERVICE,
                    ingress_resource_role="l2_cache",
                    logical_bytes=operand_bytes,
                    signature=service.signature,
                ),)
            else:
                _, local_counts = _routing(kernel)
                n_tiles = math.ceil(projection_n / tile_n)
                programs_by_active_rows = {}
                for count in local_counts:
                    full_tiles, tail_rows = divmod(count, tile_m)
                    if full_tiles:
                        if tile_m in programs_by_active_rows:
                            programs_by_active_rows[tile_m] += (
                                full_tiles * n_tiles)
                        else:
                            programs_by_active_rows[tile_m] = (
                                full_tiles * n_tiles)
                    if tail_rows:
                        if tail_rows in programs_by_active_rows:
                            programs_by_active_rows[tail_rows] += n_tiles
                        else:
                            programs_by_active_rows[tail_rows] = n_tiles
                activation_replay, weight_replay = (
                    _gpu_operand_replay_factors(kernel))
                access_class_demands = tuple(
                    MemoryAccessClassDemand(
                        service=_GROUPED_OPERAND_SERVICE,
                        ingress_resource_role="l2_cache",
                        logical_bytes=float(
                            program_count
                            * projection_k
                            * element_bytes
                            * (
                                active_rows * activation_replay
                                + tile_n * weight_replay)),
                        signature=services_by_active_rows[
                            active_rows].signature,
                    )
                    for active_rows, program_count in sorted(
                        programs_by_active_rows.items()))
                segmented_operand_bytes = math.fsum(
                    demand.logical_bytes for demand in access_class_demands)
                if not math.isclose(
                        segmented_operand_bytes, operand_bytes,
                        rel_tol=1e-12, abs_tol=1e-6):
                    raise ValueError(
                        "grouped FUSED_MOE masked-row services do not "
                        "conserve operand traffic")
        operand_path = MemoryPathDemand(
            name="operand_read",
            access_kind="read",
            initial_transactions=operand_bytes / l2_transaction_bytes,
            nodes=tuple(operand_nodes),
            source=activation_path.source,
            queues=activation_path.queues,
            access_class_demands=access_class_demands,
        )
        paths = [operand_path, *routed_weight_paths, output_path]
        demand_by_path = None
    else:
        _, tile_n, _ = _tile(kernel)
        activation_replay, _ = _gpu_operand_replay_factors(kernel)
        logical_bytes = float(
            activation_replay
            * routed_rows
            * projection_k
            * math.ceil(projection_n / tile_n)
            * element_bytes)
        gather = _gpu_indirect_gather_service(kernel, hardware)
        if gather is None:
            # Triton masks an incomplete K iteration.  The launch and its
            # logical bytes remain valid, but a full-BK gather measurement
            # cannot be reused for a BK tail.  Keep the aggregate memory path
            # and its explicit unsupported typed-service limitation instead
            # of fabricating a matching service signature.
            return inp
        demand_by_path = {
            "activation_read": MemoryAccessClassDemand(
                service=gather.service,
                ingress_resource_role="l2_cache",
                logical_bytes=logical_bytes,
                signature=gather.signature,
            ),
        }
    if not grouped_service:
        matching_paths = tuple(
            path for path in inp.memory_paths if path.name == "activation_read")
        if len(matching_paths) != 1:
            raise ValueError(
                "FUSED_MOE gather service requires exactly one activation path")
        if matching_paths[0].access_class_demands:
            raise ValueError(
                "FUSED_MOE activation path already has a typed service")
        paths = []
        for path in inp.memory_paths:
            if path.name in demand_by_path:
                paths.append(dataclasses.replace(
                    path, access_class_demands=(demand_by_path[path.name],)))
            elif path.name in (
                    "activation_read", "weight_read", "routed_weight_read",
                    "output_write"):
                paths.append(path)
            else:
                raise ValueError(
                    "FUSED_MOE gather service encountered an unexpected "
                    f"memory path: {path.name!r}")
    absent_limitation = "moe_gather_service_class_not_separated"
    if absent_limitation not in inp.limitations:
        raise ValueError(
            "FUSED_MOE gather capability cannot clear an absent limitation")
    limitations = tuple(
        value for value in inp.limitations
        if value != absent_limitation
        and not (
            combined_service is not None
            and combined_service.replay_to_dram_fraction is not None
            and value == "moe_l2_residency_order_unavailable"))
    return dataclasses.replace(
        inp,
        memory_paths=tuple(paths),
        limitations=limitations,
    )


def _marlin_alignment_transfers(rows, experts, capacity, blocks):
    prepare = [{"stage": "routing_count_fill", "read": 4 * rows + 4 * (experts + 1),
                "write": 4 * (capacity + blocks + 1 + experts + 1)},
               {"stage": "routing_sort", "read": 8 * rows, "write": 8 * rows}]
    if rows < 1024 and experts <= 64:
        prepare = [{"stage": "routing_align_small", "read": 8 * rows,
                    "write": 4 * (capacity + blocks + 1 + rows)}]
    return prepare


def _dsv4_masked_token_domain(kernel):
    tokens = kernel.shape["tokens"]
    valid = kernel.attributes["source_valid_tokens"] if "source_valid_tokens" in kernel.attributes else tokens
    if (type(valid) is not int or not 0 <= valid <= tokens
            or valid < tokens and ("source_padding_routing" not in kernel.attributes
                or kernel.attributes["source_padding_routing"] != "hash_topk_masked_ids_minus_one")):
        raise ValueError("V4 masked expert rows require a proven valid-token domain")
    return tokens, valid


def dsv4_marlin_moe_source_work(kernel: KernelSpec):
    """Conditional EP-off W4A16 source math, typed uses and workspace views.

    This describes the retained modular Marlin program, not a loaded backend.
    Useful matrix FLOPs exclude padded rows; the source projection can also
    carry a separately named padded Tensor demand. Expert-dependent weight
    reads stay a coefficient rather than an invented expert assignment.
    """
    mathematical = ("mathematical_program" in kernel.attributes
        and kernel.attributes["mathematical_program"] == "dsv4_mxfp4_w4a16_swiglu_v1")
    if (kernel.kind is not KernelType.FUSED_MOE or kernel.variant != "routed_experts"
            or kernel.dtype != "bf16" or (not mathematical and (kernel.launch is None
                or kernel.launch.algorithm != "vllm_marlin_moe_mxfp4_aggregate"))
            or kernel.attributes["routed_weight_dtype"] != "mxfp4"
            or kernel.attributes["weight_group_size"] != 32
            or (kernel.attributes["expert_parallel_size"] != 1
                and "source_projection_scope" not in kernel.attributes and "modular_marlin_source" not in kernel.attributes)
            or kernel.attributes["swiglu_limit"] is None):
        raise ValueError("V4 Marlin source work requires clamped BF16/MXFP4 W4A16 with EP off or a bound local-expert map")
    topk, hidden, intermediate = (kernel.shape[name] for name in
                                         ("topk", "hidden", "intermediate"))
    tokens, valid_tokens = _dsv4_masked_token_domain(kernel)
    logical_intermediate = (kernel.attributes["source_logical_intermediate"]
        if "source_logical_intermediate" in kernel.attributes else intermediate)
    if logical_intermediate <= 0 or logical_intermediate > intermediate or logical_intermediate % 32:
        raise ValueError("V4 Marlin logical intermediate must be positive, group32-aligned and no wider than storage")
    if hidden % 64 or intermediate % 32:
        raise ValueError("V4 Marlin checkpoint-repack source requires N%64=0 and K%32=0 for both matrices")
    rows = sum(kernel.attributes["local_tokens_per_expert"])
    if kernel.attributes["expert_parallel_size"] == 1 and rows != valid_tokens * topk:
        raise ValueError("V4 Marlin EP-off source rows must conserve valid tokens*topk")
    activation = rows * intermediate
    # A nonempty EP rank can own experts but receive no assignments in
    # this step. Its zero contribution is still materialized and reduced.
    if rows == 0 and mathematical:
        activation_source = {"baseline_demand": {"compute_fma": 0, "compute_sfu": 0, "compute_alu": 0},
                             "source_negation_programs": {}, "unpriced_source_actions": []}
    else:
        activation_source = clamped_silu_source_arithmetic(activation, kernel.dtype)
    common_elements = max(rows * max(intermediate, hidden), tokens * hidden)
    second_elements = rows * max(2 * intermediate, hidden)
    second_offset = -(-(2 * common_elements) // 256) * 256
    requested_workspace_bytes = second_offset + -(-(2 * second_elements) // 256) * 256

    def use(role, dtype, elements, width, access, stage):
        return {"role": role, "dtype": dtype, "elements": elements, "bytes": elements * width,
                "access": access, "stage": stage}

    expert_scope = ("EP-off" if kernel.attributes["expert_parallel_size"] == 1
                    else "rank-local mathematical EP projection")
    work = {
        "source_condition": (f"CUDA modular Marlin W4A16, {expert_scope}, no LoRA, SILU with clamp; "
                             "input_dtype=None/BF16, apply_router_weight_on_input=False; "
                             + ("declared valid INT32 topk_ids, no token mask" if valid_tokens == tokens else
                                "physical INT32 topk_ids with trailing -1 mask; masked IDs create no routes")),
        "routed_rows": rows,
        "geometry": {"logical_intermediate": logical_intermediate,
            "storage_intermediate": intermediate,
            "marlin_padding_columns": intermediate - logical_intermediate},
        "mathematical_primitives": {
            "useful_w13_tensor_flops": 4 * rows * hidden * logical_intermediate,
            "useful_w2_tensor_flops": 2 * rows * hidden * logical_intermediate,
            "activation_fp32_multiply": 2 * activation, "activation_fp32_add": 2 * activation,
            "activation_fp32_divide": activation, "activation_fp32_exp": activation,
            "activation_sign_negate": 2 * activation, "activation_fp32_minmax": 3 * activation,
            "activation_intermediate_bf16_rounding_values": activation,
            "router_weight_bf16_multiply": rows * hidden,
            "minimal_topk_fp32_add": valid_tokens * hidden * (topk - 1) if kernel.attributes["expert_parallel_size"] == 1 else None,
            "source_topk_fp32_add": rows * hidden},
        "activation_resource_groups": activation_source["baseline_demand"],
        "activation_negation_programs": activation_source["source_negation_programs"],
        "activation_unpriced_source_actions": activation_source["unpriced_source_actions"],
        "router_weight_source_program": {
            "operation": "multiply", "input_dtype": "bf16", "weight_input_dtype": "fp32",
            "weight_converted_to": "bf16", "output_dtype": "bf16",
            "mathematical_flops": rows * hidden, "source_packed_lanes": 2,
            "mapped_resource_role": None, "native_issue_service_priced": False,
            "scope": "typed BF16 mathematical multiply; conversion, rounding and packed issue service not priced by INT32 or inferred FP32 throughput"},
        "dequant_source_program": {
            "condition": "BF16/MXFP4 E2M1 with E8M0 group32 scales; dequant_skip_flop=False; no zero point",
            "host_scale_preparation": "checkpoint E8M0 -> params_dtype BF16 -> Marlin permutation -> E8M0",
            "host_scale_group4_permutation": [0, 2, 1, 3], "host_preparation_is_per_forward_work": False,
            "packed_fragment_prepare": "b_quant_1=q; b_quant_0=q<<8",
            "dequant_call_nibble_offsets": [8, 24, 12, 28],
            "weight_bit_placement": "bf16_bits = ((nibble & 8) << 12) | ((nibble & 7) << 6)",
            "weight_bias_multiply": {"dtype": "bf16", "packed_lanes": 2, "bias_power_of_two": 126},
            "group_scale_decode": {"storage_dtype": "e8m0", "output_dtype": "bf16", "byte_to_bits": "scale_byte << 7",
                "source_word_byte_order": [0, 2, 1, 3],
                "exceptional_bytes": [
                    {"byte": 0, "source_value": "zero", "generic_E8M0_value": "2^-127"},
                    {"byte": 255, "source_value": "positive_infinity", "generic_E8M0_value": "NaN"}]},
            "group_scale_multiply": {"dtype": "bf16", "packed_lanes": 2},
            "ordered_value_program": ["integer bit placement", "BF16 bias multiply", "BF16 group-scale multiply", "BF16 MMA operand"],
            "per_weight_value_bf16_multiply_sites": 2, "scale_decode_values_per_unique_group_scale": 8,
            "global_dequant_tensor_materializations": [], "fragment_storage": "thread-local FragB/FragS values",
            "generic_MXFP4_numerical_equivalence_asserted": False,
            "checkpoint_values_or_BF16_intrinsic_lowering_bound": False,
            "mapped_resource_role": None, "native_issue_service_priced": False},
        "operands": (
            use("hidden_row_uses", "bf16", rows * hidden, 2, "read", "w13"),
            use("gate_up", "bf16", 2 * activation, 2, "write", "w13"),
            use("gate_up", "bf16", 2 * activation, 2, "read", "activation"),
            use("activated", "bf16", activation, 2, "write", "activation"),
            use("activated", "bf16", activation, 2, "read", "w2"),
            use("selected_weights", "fp32", rows, 4, "read", "w2"),
            use("weighted_expert_output", "bf16", rows * hidden, 2, "write", "w2"),
            use("weighted_expert_output", "bf16", rows * hidden, 2, "read", "reduce"),
            use("reduced_output", "bf16", tokens * hidden, 2, "write", "reduce")),
        "weight_payload_per_active_expert": {
            "packed_e2m1_dtype": "int32", "packed_e2m1_bytes": 3 * hidden * intermediate // 2,
            "group_size": 32, "scale_dtype": "fp8_e8m0", "scale_element_bytes": 1,
            "scale_elements": 2 * intermediate * (hidden // 32) + hidden * (intermediate // 32)},
        "checkpoint_repack_source_program": {
            "condition": "BF16 activations, E2M1 packed checkpoint rows, group32; N%64=0,K%32=0; contiguous final checkpoint dimension",
            "checkpoint_weight_dtype": "uint8", "checkpoint_scale_storage_dtype": "uint8",
            "prepared_weight_dtype": "int32", "prepared_scale_dtype": "fp8_e8m0",
            "values_per_prepared_word": 8, "weight_value_bits": 4,
            "host_weight_view": "weight[expert].view(int32).T.contiguous()",
            "repack_tile_shape_N_K": [64, 16], "prepared_words_per_tile": 128,
            "word_offset": "(tile_k*(N//64)+tile_n)*128+lane*4+warp",
            "source_n": "tile_n*64+warp*16+lane//4+((j//2)%2)*8",
            "source_k": "tile_k*16+2*(lane%4)+j//4+(j%2)*8",
            "coordinate_domain": "warp in[0,4),lane in[0,32),word nibble j in[0,8)",
            "scale_reorder_l": "(p//4)*4+[0,2,1,3][p%4]",
            "scale_transposed_index_grouped64": "(l//64)*64+(l%64)//8+8*(l%8)",
            "scale_transposed_index_single32": "(l//32)*32+2*((l%32)//8)+(l%2)+8*((l%8)//2)",
            "scale_checkpoint_coordinates": "n=t%N,group_k=t//N",
            "matrices": [{"stage": stage, "N": n, "K": k,
                "checkpoint_weight_shape": [kernel.shape["experts"], n, k // 2],
                "host_qweight_shape": [k // 8, n],
                "prepared_weight_shape": [kernel.shape["experts"], k // 16, 2 * n],
                "source_prepared_weight_tensor_bytes": kernel.shape["experts"] * n * k // 2,
                "checkpoint_scale_shape": [kernel.shape["experts"], n, k // 32],
                "prepared_scale_shape": [kernel.shape["experts"], k // 32, n],
                "scale_base_permutation": "grouped64" if k > 32 else "single32"}
                for stage, n, k in (("w13", 2 * intermediate, hidden), ("w2_with_router_weight", hidden, intermediate))],
            "expert_views_share_final_tensor": True, "expert_regions_disjoint": True,
            "final_weight_aliases_checkpoint_or_per_expert_result": False,
            "preparation_is_per_forward_work": False, "added_forward_payload_bytes": 0,
            "MMA_fragment_reader_or_actual_checkpoint_values_bound": False},
        "weight_reader_source_program": {
            "condition": "BF16/E2M1/E8M0 group32 source, contiguous prepared parameters and valid expert/slice indices",
            "copy_unit_bytes": 16, "packed_weight_tensor_dtype": "int32", "scale_tensor_dtype": "fp8_e8m0",
            "configurations_TK_TN_threads": [[128, 128, 256], [64, 256, 256], [64, 128, 128], [128, 64, 128]],
            "iterations": "I=TN*TK//(32*threads)",
            "global_B_int4_index": "expert*N*K//32+(slice_row*TK//16+stage_row)*(N//2)+slice_col*(TN//2)+stage_col",
            "shared_B_int4_read": "(TN//2)*q+tid+(tid//(TN//2))*((TN//2)*(I-1))",
            "warp_n": "(tid//32)%(TN//64)", "warp_k": "(tid//32)//(TN//64)",
            "subtile_n": "slice_col*TN+warp_n*64+j*16", "subtile_k": "slice_row*TK+16*(warp_k*I+q)",
            "regular_weight_B_n": "subtile_n+8*half+lane//4",
            "regular_weight_B_k": "subtile_k+2*(lane%4)+(v%2)+8*(v//2)",
            "M8_weight_A_n": "subtile_n+lane//4+8*((v//2)%2)",
            "M8_weight_A_k": "subtile_k+2*(lane%4)+(v%2)+8*(v//4)",
            "M8_weight_A_word_order": [["frag_b0", 0], ["frag_b1", 0], ["frag_b0", 1], ["frag_b1", 1]],
            "MMA_opcode": "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
            "weight_operand_dtype": "bf16", "accumulator_dtype": "fp32",
            "operand_layout_source": "CUTLASS SM80_16x8x16_F32BF16BF16F32_TN A/B traits; same source PTX opcode",
            "packed_read_bytes_per_matrix_M_block": "N*K//2", "scale_read_bytes_per_matrix_M_block": "N*K//32",
            "prefetch_count": "min(R,S-1)+max(R-S+1,0)=R for assigned K tiles R>=0 and stages S>=2",
            "selected_configuration_or_GPU_order_bound": False,
            "activation_ldsm_output_or_numerical_MMA_bound": False,
            "cache_or_physical_DRAM_transactions_bound": False},
        "semantic_fields": {
            "activation_result_rounding_dtype": "bf16", "rounding_before_up_multiply": True,
            "alpha": 1.0, "beta": 0.0, "clamp_limit": kernel.attributes["swiglu_limit"],
            "router_weight_applied_on_input": False, "router_weight_multiply_dtype": "bf16",
            "router_weight_converted_from_fp32_before_multiply": True,
            "w2_result_rounding_before_router_weight": "bf16",
            "topk_accumulator_dtype": "fp32", "topk_accumulator_initial_value": 0.0,
            "topk_source_add_includes_zero_seed": True,
            "reduced_output_dtype": "bf16",
            "activation_intermediate_is_global_allocation": False},
        "source_views": (
            {"role": "gate_up", "base": "intermediate_cache13", "shape": (rows, 2 * intermediate), "new_allocation": False},
            {"role": "weighted_expert_output", "base": "intermediate_cache13", "shape": (rows, hidden), "new_allocation": False},
            {"role": "activated", "base": "intermediate_cache2", "shape": (rows, intermediate), "new_allocation": False}),
        "modular_buffer_program": {
            "condition": "FusedMoEKernelModularImpl.apply; Standard contiguous 2D BF16 input; EP-off/no LoRA; source output alias matches shape/dtype/device",
            "workspace_dtype": "bf16", "workspace_manager_backing_dtype": "uint8",
            "simultaneous_requests_share_backing": True, "request_alignment_bytes": 256,
            "requests": (
                {"role": "common_workspace", "offset_bytes": 0, "elements": common_elements, "bytes": 2 * common_elements},
                {"role": "workspace2", "offset_bytes": second_offset, "elements": second_elements, "bytes": 2 * second_elements}),
            "requested_workspace_bytes": requested_workspace_bytes,
            "requested_bytes_are_peak_capacity_or_traffic": False,
            "view_regions": (
                {"role": "activated", "offset_bytes": 0, "bytes": 2 * rows * intermediate,
                 "shape": (rows, intermediate), "strides_elements": (intermediate, 1)},
                {"role": "gate_up", "offset_bytes": second_offset, "bytes": 4 * rows * intermediate,
                 "shape": (rows, 2 * intermediate), "strides_elements": (2 * intermediate, 1)},
                {"role": "weighted_expert_output", "offset_bytes": second_offset, "bytes": 2 * rows * hidden,
                 "shape": (rows, hidden), "strides_elements": (hidden, 1)},
                {"role": "provisional_fused_out", "offset_bytes": 0, "bytes": 2 * tokens * hidden,
                 "shape": (tokens, hidden), "strides_elements": (hidden, 1)}),
            "resize_flatten_slice_view_allocates": False,
            "gate_up_and_weighted_expert_output_overlap": True,
            "gate_up_read_finishes_before_weighted_output_write": True,
            "workspace13_used_as_intermediate_cache2": True,
            "workspace2_used_as_intermediate_cache13": True,
            "provisional_fused_out_replaced_before_write": True,
            "output": {"dtype": "bf16", "shape": (tokens, hidden), "fresh_empty_like_hidden_states": True,
                       "aliases_workspace_or_input": False, "source_finalizer_receives_same_output_object": True},
            "empty_initialization_write_bytes": 0, "finalize_self_copy_bytes": 0,
            "actual_workspace_lane_capacity_addresses_or_GPU_order_bound": False,
            "scope": "source buffer requests/views and serial overwrite order; routing buffers, FP32 GEMM scratch, dequant temporaries, concurrent lane ownership and runtime remain separate"},
        "source_stage_order": ("w13", "activation", "w2_with_router_weight", "topk_reduce"),
        "declared_routing_is_checkpoint_assignment": False,
        "actual_provider_bound": False, "actual_workspace_capacity_bound": False,
        "scope": "useful math and per-stage source payload uses; expert assignment, GEMM padding, routing alignment, FP32 GEMM scratch and library instructions remain separate",
    }
    # These are logical stage programs, not four asserted GPU launches. The
    # wrapper materializes each producer before the next consumer runs.
    stages = []
    for stage, tensor, fma, alu, sfu, packed, scales in (
            ("w13", 4 * rows * hidden * intermediate, 0, 0, 0,
             hidden * intermediate, 2 * intermediate * (hidden // 32)),
            ("activation", 0, activation_source["baseline_demand"]["compute_fma"],
             0, activation_source["baseline_demand"]["compute_sfu"], 0, 0),
            ("w2_with_router_weight", 2 * rows * hidden * intermediate, 0, 0, 0,
             hidden * intermediate // 2, hidden * (intermediate // 32)),
            # All three no-mask source forms accumulate from FP32 zero.
            # Count each source +=, including the first term. This is not
            # an assertion about compiler seed elimination or instructions.
            ("topk_reduce", 0, rows * hidden, 0, 0, 0, 0)):
        operand_stage = {"w2_with_router_weight": "w2", "topk_reduce": "reduce"}
        role_stage = operand_stage[stage] if stage in operand_stage else stage
        stages.append({"stage": stage,
            "demand": {"compute_tensor": tensor, "compute_vector": 0,
                "compute_reduction": 0, "compute_fma": fma, "compute_alu": alu, "compute_sfu": sfu},
            "unpriced_typed_math": ([work["router_weight_source_program"]]
                if stage == "w2_with_router_weight" else []),
            "nonweight_read_write_bytes": {access: sum(operand["bytes"] for operand in work["operands"]
                if operand["stage"] == role_stage and operand["access"] == access)
                for access in ("read", "write")},
            "weight_payload_per_active_expert_bytes": {"packed_e2m1": packed, "fp8_e8m0_scales": scales}})
    if mathematical:
        # Retain only padding already present in the reference shard.
        # No provider tile, CU count, locks or scratch are inferred.
        active = sum(count > 0 for count in kernel.attributes["local_tokens_per_expert"])
        for stage in stages:
            payload = dict(stage["nonweight_read_write_bytes"])
            payload["read"] += active * sum(stage["weight_payload_per_active_expert_bytes"].values())
            stage["read_write_bytes"] = payload
        work.update(stages=tuple(stages), active_experts=active, physical_launch_bound=False,
            normal_capacity_accepted=False, complete_source_service=False,
            source_condition=("declared rank-local BF16/MXFP4 W4A16 mathematical projection with replicated inputs"
                if "source_projection_scope" in kernel.attributes else
                "declared TP8 BF16/MXFP4 W4A16 mathematical projection of the retained source; no actual BW1100 Marlin/provider binding"))
        return work
    experts = kernel.shape["experts"]
    # Host source chooses this tile before the alignment custom op. This
    # derivation uses only its source arguments, not the histogram or duration.
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_marlin import marlin_alignment_geometry
    block_m, capacity = marlin_alignment_geometry(tokens, topk, experts, experts)
    blocks = (capacity + block_m - 1) // block_m
    small = rows < 1024 and experts <= 64
    if ((experts + 31) // 32) * 32 >= 1024:
        raise ValueError("Marlin alignment source requires padded_num_experts < 1024")
    if kernel.launch.tiling.tile_shape["m"] != block_m:
        raise ValueError("Marlin alignment M tile disagrees with the host source branch")
    alignment = {"block_size_m": block_m, "sorted_ids_capacity": capacity,
        "expert_ids_capacity": blocks, "post_pad_elements": 1,
        "cumsum_elements": 0 if small else experts + 1,
        "index_dtype": "int32", "sorted_sentinel": rows, "inactive_expert_sentinel": -1,
        "all_topk_ids_valid": valid_tokens == tokens, "masked_topk_ids": (tokens - valid_tokens) * topk,
        "physical_topk_ids": tokens * topk, "expert_map": None, "pad_sorted_ids": False,
        "program": "small_batch_expert" if small else "count_fill_then_sort",
        "source_sort_global_atomic_adds": 0 if small else rows,
        "sorted_initialization_and_overwrite_are_distinct_writes": True,
        "source_allocations_are_actual_live_capacity": False,
        "scope": "logical source payload, including unique prefix-boundary reads and per-route atomic read/modify/write; not compiled loads, atomic service time or DRAM traffic"}
    work["routing_alignment"] = alignment
    prepare = _marlin_alignment_transfers(tokens * topk, experts, capacity, blocks)
    prefix = [{"stage": part["stage"], "demand": {role: 0 for role in stages[0]["demand"]},
        "unpriced_typed_math": [],
        "nonweight_read_write_bytes": {access: part[access] for access in ("read", "write")},
        "weight_payload_per_active_expert_bytes": {"packed_e2m1": 0, "fp8_e8m0_scales": 0}}
        for part in prepare]
    work["workspace_zero"] = {"condition": "modular Marlin no-LoRA default workspace=None; existing=None",
        "dtype": "int32", "elements_per_sm": 4, "bytes_per_sm": 16,
        "initial_value": 0, "initialization_count_per_moe_call": 1,
        "shared_by": ("w13", "w2_with_router_weight"),
        "following_lock_accesses_bound": False, "actual_allocator_binding_verified": False}
    workspace = {"stage": "workspace_zero", "demand": {role: 0 for role in stages[0]["demand"]},
        "unpriced_typed_math": [],
        "nonweight_read_write_bytes": {"read": 0, "write": 0},
        "weight_payload_per_active_expert_bytes": {"packed_e2m1": 0, "fp8_e8m0_scales": 0}}
    stages = prefix + [workspace] + stages
    for stage in stages:
        stage["read_write_bytes_per_sm"] = {"read": 0, "write": 16 if stage["stage"] == "workspace_zero" else 0}
        matrix = stage["stage"] in ("w13", "w2_with_router_weight")
        stage["metadata_read_bytes_per_active_m_block"] = 4 * (block_m + 1) if matrix else 0
        stage["metadata_read_bytes_per_stage"] = 4 if matrix else 0
    work["source_stage_order"] = [stage["stage"] for stage in stages]
    work["roofline_stage_templates"] = stages
    work["gemm_metadata"] = {
        "index_dtype": "int32", "element_bytes": 4,
        "active_m_blocks_rule": "sum(ceil(count_e / block_size_m)) for declared valid expert histogram",
        "sorted_ids_elements_per_active_m_block": block_m,
        "expert_ids_elements_per_active_m_block": 1, "post_pad_elements_per_gemm": 1,
        "sorted_ids_backing_elements": capacity, "expert_ids_backing_elements": blocks,
        "sorted_ids_producer": "routing_align_small" if small else "routing_sort",
        "expert_ids_and_post_pad_producer": "routing_align_small" if small else "routing_count_fill",
        "consumers": ("w13", "w2_with_router_weight"),
        "padding_sentinel": rows, "allocation_tail_is_read": False,
        "input_row_mappings": (
            {"stage": "w13", "top_k": topk, "input_rows": tokens, "output_rows": rows,
             "input_row": "sorted_route_id // top_k", "output_row": "sorted_route_id"},
            {"stage": "w2_with_router_weight", "top_k": 1, "input_rows": rows, "output_rows": rows,
             "input_row": "sorted_route_id // top_k", "output_row": "sorted_route_id"}),
        "valid_route_id_domain": (0, rows),
        "valid_rows_count_expression": "count(sorted_route_id < prob_m * top_k) per active m block",
        "activation_read_guard": "row < block_num_valid_tokens", "output_scatter_guard": "row < block_num_valid_tokens",
        "within_expert_order_binding_asserted": False,
        "scope": "unique per-GEMM active-prefix input payload and source row mapping under declared routing; not CTA/split replay, DRAM traffic or checkpoint expert IDs"}
    # ops.cu requests a fresh FP32 scratch tensor for each GEMM. Its size is
    # independent of selected thread_n/thread_k, but traffic is not: the
    # kernel only reduces through C_tmp for multi-block slices.
    work["fp32_scratch_templates"] = [
        {"stage": stage, "dtype": "fp32", "element_bytes": 4,
         "allocation_condition": "use_fp32_reduce && !use_atomic_add",
         "use_fp32_reduce": True, "use_atomic_add": False,
         "sorted_capacity_term_elements": size_n * capacity,
         "per_sm_cap_elements": 4 * block_m * 256,
         "max_thread_n": 256, "m8_allocation_factor": 2 if block_m == 8 else 1,
         "allocation_rule": "min(sorted_capacity_term_elements, sm_count * per_sm_cap_elements) * m8_allocation_factor",
         "initialization": "empty, not zero-filled", "producer_dtype": "fp32", "consumer_dtype": "fp32",
         "access_condition": "slice_count > 1 && !use_atomic_add",
         "reads_previous_partial_if": "!first", "writes_partial_if": "!last",
         "read_write_bytes": None, "additional_fp32_additions": None,
         # BF16 uses thread_n_blocks/4 active warps and 8*M16 fragment
         # vectors per lane. A vector carries four FP32 values. The m8
         # specialization masks odd fragment indices; other M tiles use
         # the exact fragment row predicate, which is not live-row bytes.
         "fp32_values_per_n_column_by_valid_rows": [None] + [
             8 if block_m == 8 else 2 * sum(min(max(valid - 16 * group, 0), 8)
                 for group in range((block_m + 15) // 16)) for valid in range(1, block_m + 1)],
         "partial_access_rule": "V=thread_n*values_per_n_column[valid_rows]; read=4*V if !first else 0; write=4*V if !last else 0; FP32_add=V if !first else 0",
         "thread_n_source_candidates": (64, 128) if block_m <= 16 else (64, 128, 256),
         "per_slice_active_lane_tail_guard_bound": True,
         "selected_slice_census_bound": False,
         "lifetime": "local tensor of one moe_wna16_marlin_gemm call; W13 and W2 source uses are serial",
         "physical_allocation_or_cross_stage_reuse_bound": False,
         "scope": "requested source extent and conditional typed reduction; extent is not bytes touched or normal capacity"}
        for stage, size_n in (("w13", 2 * intermediate), ("w2_with_router_weight", hidden))]
    routing_objects = [("sorted_token_ids", capacity, "alignment through W2"),
                       ("expert_ids", blocks, "alignment through W2"),
                       ("num_tokens_post_padded", 1, "alignment through W2")]
    if not small:
        routing_objects.append(("cumsum", experts + 1, "local to alignment custom-op enqueue"))
    zero_objects = [("alignment", "expert_map", "int32")]
    for stage in ("w13", "w2_with_router_weight"):
        zero_objects.extend((stage, role, dtype) for role, dtype in (
            ("a_scales", "fp32"), ("global_scale", "fp32"), ("b_bias", "bf16"), ("b_zeros", "bf16")))
    work["tensor_object_program"] = {
        "condition": ("successful CUDA Standard no-DP/EP modular Marlin W4A16; no LoRA, bias, zero-point or input quantization; "
            + ("valid routes" if valid_tokens == tokens else "physical routes with a masked tail; masked IDs create no expert work")),
        "prepare": {"hidden_states_alias": True,
                    "activation_scale": "None or borrowed prepare scale, unused by Marlin W4A16",
                    "topk_weights_alias": True, "topk_ids_alias": True,
                    "expert_tokens_meta": None, "expert_map": None,
                    "apply_router_weight_on_input": False, "global_input_copy_bytes": 0},
        "routing_buffers": [
            {"role": role, "dtype": "int32", "shape": [elements], "fresh": True,
             "initialization": "empty; source alignment kernels initialize consumed regions",
             "lifetime": lifetime}
            for role, elements, lifetime in routing_objects],
        "zero_extent_objects": [
            {"stage": stage, "role": role, "dtype": dtype, "elements": 0,
             "initialization_write_bytes": 0, "payload_access_bytes": 0,
             "lifetime": "local to the custom-op enqueue"}
            for stage, role, dtype in zero_objects],
        "storage_program_bindings": ["modular_buffer_program", "workspace_zero", "fp32_scratch_templates"],
        "parameter_program_bindings": ["checkpoint_repack_source_program", "weight_payload_per_active_expert"],
        "GEMM_returns_supplied_C": ["w13", "w2_with_router_weight"],
        "activation_input_view": {"base": "gate_up", "shape": [rows, 2 * intermediate],
            "strides_elements": [2 * intermediate, 1], "offset_elements": 0, "allocates": False},
        "reduction_input_view": {"base": "weighted_expert_output", "shape": [tokens, topk, hidden],
            "strides_elements": [topk * hidden, hidden, 1], "offset_elements": 0, "allocates": False},
        "activation_input_view_allocates": False, "reduction_input_view_allocates": False,
        "output": {"dtype": "bf16", "shape": [tokens, hidden], "fresh_empty_like_hidden_states": True,
                   "aliases_input_parameters_routes_or_workspace": False,
                   "written_by": "topk_reduce", "finalizer_returns_same_object": True},
        "buffer_lifetimes": [
            {"role": "gate_up", "producer": "w13", "last_reader": "activation"},
            {"role": "activated", "producer": "activation", "last_reader": "w2_with_router_weight"},
            {"role": "weighted_expert_output", "producer": "w2_with_router_weight", "last_reader": "topk_reduce"}],
        "FP32_scratch": "fresh per-GEMM local tensor, serial W13/W2 source lifetimes; conditional accesses stay parameterized",
        "register_dequant_global_tensors": [], "finalize_copy_bytes": 0,
        "arena_base_capacity_lane_and_GPU_fences_bound": False,
        "scope": "source tensor identity/views/temporaries/lifetimes; not selected slice traffic, actual allocator or provider"}
    return work


def _dsv4_marlin_sm_count(kernel: KernelSpec, hardware):
    if kernel.hardware_id != hardware.hardware_id:
        raise ValueError("Marlin scratch hardware identity disagrees with KernelSpec")
    sm_count = hardware.num_compute_units
    if isinstance(sm_count, bool) or sm_count <= 0 or int(sm_count) != sm_count:
        raise ValueError("Marlin scratch requires a positive integral hardware SM count")
    return int(sm_count)


@runtime_lru_cache(maxsize=256)
def _marlin_stream_partition(total, k_tiles, grid_blocks):
    """Return the Stream-K tail columns and contiguous panels per CTA."""
    tail = total
    if total > grid_blocks:
        tail = total % grid_blocks
        if 3 * tail <= grid_blocks:
            tail += grid_blocks
    iterations = (k_tiles * tail + grid_blocks - 1) // grid_blocks
    return tail, iterations


def _marlin_source_extra_partials(m_blocks, size_n, size_k, thread_k, thread_n, grid_blocks):
    """Two-tile Stream-K control only, not a selected native launch."""
    n_tiles, k_tiles = size_n // thread_n, size_k // thread_k
    total = m_blocks * n_tiles
    tail, iterations = _marlin_stream_partition(total, k_tiles, grid_blocks)
    extra = [0] * m_blocks
    for column in range(tail):
        begin, end = column * k_tiles, (column + 1) * k_tiles
        fragments = (end - 1) // iterations - begin // iterations + 1
        extra[(total - tail + column) // n_tiles] += fragments - 1
    return tuple(extra)


def dsv4_marlin_scratch_census(valid_rows, *, block_m, size_n, size_k, thread_k, thread_n, grid_blocks):
    """FP32 scratch accesses conditional on explicit source configuration.

    The V4 BF16/MXFP4 group32 path has group_blocks=2, smaller than each
    candidate thread_k_blocks, so its stripe length has no group rounding.
    A column with R partials has R-1 readers, R-1 writers and R-1 additions
    of the same guarded FP32 fragment. DP columns have R=1 and touch none.
    """
    integers = (block_m, size_n, size_k, thread_k, thread_n, grid_blocks)
    if any(type(value) is not int or value <= 0 for value in integers):
        raise ValueError("Marlin conditional census requires positive integer geometry")
    if (block_m not in (8, 16, 32, 48, 64) or thread_k not in (64, 128)
            or thread_n not in ((64, 128) if block_m <= 16 else (64, 128, 256))
            or size_n % thread_n or size_k % thread_k):
        raise ValueError("Marlin conditional census requires source-admissible V4 group32 tiles")
    if (not isinstance(valid_rows, tuple) or not valid_rows
            or any(type(rows) is not int or not 1 <= rows <= block_m for rows in valid_rows)):
        raise ValueError("Marlin conditional census requires nonempty valid M-block row counts")
    total = len(valid_rows) * (size_n // thread_n)
    if (any(value >= 2**31 for value in integers) or total >= 2**31
            or (size_k // thread_k) * min(total, 2 * grid_blocks) + grid_blocks >= 2**31):
        raise ValueError("Marlin conditional census exceeds source INT32 control domain")
    extra = _marlin_source_extra_partials(len(valid_rows), size_n, size_k, thread_k, thread_n, grid_blocks)
    values = 0
    for rows, merges in zip(valid_rows, extra, strict=True):
        per_column = (8 if block_m == 8 else
                      2 * sum(min(max(rows - 16 * group, 0), 8) for group in range((block_m + 15) // 16)))
        values += merges * thread_n * per_column
    return {"thread_k": thread_k, "thread_n": thread_n, "grid_blocks": grid_blocks,
        "read_bytes": 4 * values, "write_bytes": 4 * values, "fp32_additions": values,
        "extra_partial_count": sum(extra)}


def _dsv4_marlin_scratch_bounds(kernel, sm_count, block_m):
    histogram = kernel.attributes["local_tokens_per_expert"]
    valid_rows = tuple(rows for count in histogram for rows in
        ([block_m] * (count // block_m) + ([count % block_m] if count % block_m else [])))
    if kernel.launch.parameters["padded_rows"] != len(valid_rows) * block_m:
        raise ValueError("Marlin scratch census padding disagrees with the declared histogram")
    hidden, intermediate, tokens, topk = (kernel.shape[name] for name in ("hidden", "intermediate", "tokens", "topk"))
    candidates = ((128, 128), (64, 128), (128, 64)) if block_m <= 16 else ((64, 256), (64, 128), (128, 64))
    stages = []
    for name, n, k in (("w13", 2 * intermediate, hidden), ("w2_with_router_weight", hidden, intermediate)):
        configurations = []
        for tk, tn in candidates:
            if k % tk or n % tn:
                continue
            limit = min(4 if block_m <= 16 else 2, max((n // tn) * tokens * topk * 4 // sm_count, 1))
            for blocks_per_sm in range(1, limit + 1):
                configuration = dsv4_marlin_scratch_census(valid_rows,
                    block_m=block_m, size_n=n, size_k=k, thread_k=tk, thread_n=tn,
                    grid_blocks=sm_count * blocks_per_sm)
                configuration["tile_source_work"] = dsv4_marlin_tile_source_work(valid_rows,
                    block_m=block_m, size_n=n, size_k=k, thread_k=tk, thread_n=tn,
                    grid_blocks=sm_count * blocks_per_sm)
                configuration["metadata_source_work"] = dsv4_marlin_metadata_source_work(valid_rows,
                    block_m=block_m, size_n=n, size_k=k, thread_k=tk, thread_n=tn,
                    grid_blocks=sm_count * blocks_per_sm, mul_topk_weights=name == "w2_with_router_weight")
                configurations.append(configuration)
        if not configurations:
            raise ValueError("Marlin source configuration domain is empty")
        stages.append({"stage": name, "configuration_superset": configurations,
            "bounds": {field: {"lower": min(item[field] for item in configurations),
                               "upper": max(item[field] for item in configurations)}
                       for field in ("read_bytes", "write_bytes", "fp32_additions")}})
    return {"stages": stages, "declared_routing_is_checkpoint_assignment": False,
        "selected_source_configuration_bound": False, "bounds_used_for_prediction": False,
        "source_domain": "BF16/MXFP4 group32, valid histogram; auto candidate tiles and possible blocks_per_sm; kernel availability/numRegs/shared-memory selection remain unbound",
        "scope": "conditional source access census and enclosing bounds, not point traffic, duration, peak allocation or native provider acceptance"}


def dsv4_marlin_tile_source_work(valid_rows, *, block_m, size_n, size_k, thread_k, thread_n, grid_blocks):
    """Exact source counts conditional on one admissible auto configuration.

    A is fetched again for each N tile, with a live-row predicate; a K
    partition does not duplicate the K interval. The shared reduction has
    no live-row predicate, so even M tails reduce the padded accumulator.
    These counts never select a native configuration or alter point prices.
    """
    census = dsv4_marlin_scratch_census(valid_rows, block_m=block_m,
        size_n=size_n, size_k=size_k, thread_k=thread_k, thread_n=thread_n, grid_blocks=grid_blocks)
    candidates = {(128, 128): 256, (64, 128): 128, (128, 64): 128, (64, 256): 256}
    if (thread_k, thread_n) not in candidates or (block_m <= 16 and thread_n == 256):
        raise ValueError("Marlin tile work requires a source auto-config candidate")
    threads = candidates[thread_k, thread_n]
    reduction_groups = threads // (thread_n // 2)
    slices = len(valid_rows) * (size_n // thread_n) + census["extra_partial_count"]
    return {"threads": threads, "source_matrix_slices": slices,
        "activation_global_read_bytes": 2 * sum(valid_rows) * size_k * (size_n // thread_n),
        "threadblock_fp32_additions": slices * (reduction_groups - 1) * block_m * thread_n,
        "activation_read_is_physical_DRAM": False,
        "shared_reduction_counts_padded_rows": True,
        "counts_used_for_point_prediction": False}


def dsv4_marlin_metadata_source_work(valid_rows, *, block_m, size_n, size_k, thread_k, thread_n,
                                     grid_blocks, mul_topk_weights):
    """Header replay in the BF16/group32 scalar controller, per configuration.

    DP reloads every M/N tile. Stream-K keeps one header until its CTA
    crosses an M boundary; an exhausted slice does not reload. Weight
    reads include sentinel slots redirected to weight[0]. Uniform logical
    values and source-lane evaluations are separate, neither is DRAM traffic.
    """
    if type(mul_topk_weights) is not bool:
        raise ValueError("Marlin metadata requires a boolean router-weight branch")
    tile = dsv4_marlin_tile_source_work(valid_rows, block_m=block_m, size_n=size_n, size_k=size_k,
        thread_k=thread_k, thread_n=thread_n, grid_blocks=grid_blocks)
    n_tiles, k_tiles = size_n // thread_n, size_k // thread_k
    total = len(valid_rows) * n_tiles
    tail = total
    if total > grid_blocks:
        remainder = total % grid_blocks
        tail = remainder + grid_blocks if 3 * remainder <= grid_blocks else remainder
    prefix = total - tail
    stripe = (tail * k_tiles + grid_blocks - 1) // grid_blocks
    updates = [min(max(prefix - m * n_tiles, 0), n_tiles) for m in range(len(valid_rows))]
    for cta in range(grid_blocks):
        start, stop = cta * stripe, min((cta + 1) * stripe, tail * k_tiles)
        if start >= stop:
            continue
        first = (prefix + start // k_tiles) // n_tiles
        last = (prefix + (stop - 1) // k_tiles) // n_tiles
        for m in range(first, last + 1):
            updates[m] += 1
    headers = sum(updates)
    slots = block_m * headers
    weighted_slots = slots if mul_topk_weights else 0
    return {"header_updates_by_m_block": updates, "header_updates": headers,
        "sorted_ids_source_global_read_bytes": 4 * slots,
        "topk_weights_source_global_read_bytes": 4 * weighted_slots,
        "padding_weight_zero_index_reads": sum((block_m - rows) * count for rows, count in
            zip(valid_rows, updates, strict=True)) if mul_topk_weights else 0,
        "sorted_id_validity_comparisons": slots, "weight_slot_validity_comparisons": weighted_slots,
        "route_to_activation_integer_division_sites": slots,
        "expert_id_uniform_role_read_bytes": 4 * headers,
        "expert_id_source_lane_read_bytes": 4 * tile["threads"] * headers,
        "post_pad_uniform_entry_read_bytes": 4 * grid_blocks,
        "post_pad_source_lane_entry_read_bytes": 4 * tile["threads"] * grid_blocks,
        "source_reads_are_physical_DRAM": False, "counts_used_for_point_prediction": False}


def dsv4_marlin_moe_scratch_work(kernel: KernelSpec, hardware):
    """Bind requested scratch extents to declared hardware SMs, not a provider.

    No allocation bytes enter the traffic demand: slice ownership/first/last
    and active row/lane counts are still required to derive scratch accesses.
    """
    sm_count = _dsv4_marlin_sm_count(kernel, hardware)
    source = dsv4_marlin_moe_source_work(kernel)
    templates = source["fp32_scratch_templates"]
    stages = []
    for item in templates:
        elements = min(item["sorted_capacity_term_elements"], sm_count * item["per_sm_cap_elements"]) * item["m8_allocation_factor"]
        stages.append({"stage": item["stage"], "requested_elements": elements,
                       "requested_bytes": elements * item["element_bytes"], "dtype": item["dtype"]})
    return {"sm_count": sm_count, "sm_count_source": "declared HWSpec, not runtime device observation",
        "stages": stages, "requested_bytes_counted_as_traffic": False,
        "conditional_access_bounds": _dsv4_marlin_scratch_bounds(
            kernel, sm_count, source["routing_alignment"]["block_size_m"]),
        "aggregate_peak_live_bytes": None, "actual_allocator_binding_verified": False,
        "scope": "per-GEMM source requests only; no touched-byte, live allocator capacity or provider acceptance"}


def dsv4_marlin_moe_roofline_work(kernel: KernelSpec, hardware):
    """Bind source tensor padding and live payload to the declared histogram.

    Alignment's source payload is explicit; integer, atomic and compiler
    services remain unpriced. M-padding follows the source's BF16 MMA sites;
    its M8 transpose consumes eight logical rows, not sixteen. Scratch and
    cache reloads remain separate. The histogram is not checkpoint evidence.
    """
    source = dsv4_marlin_moe_source_work(kernel)
    sm_count = _dsv4_marlin_sm_count(kernel, hardware)
    active_experts = sum(count > 0 for count in kernel.attributes["local_tokens_per_expert"])
    block_m = source["routing_alignment"]["block_size_m"]
    m_blocks = sum((count + block_m - 1) // block_m for count in kernel.attributes["local_tokens_per_expert"])
    if kernel.launch.parameters["padded_rows"] != m_blocks * block_m:
        raise ValueError("Marlin metadata padded rows disagree with the declared routing histogram")
    tensor_stages = []
    for name, n, k in (("w13", 2 * kernel.shape["intermediate"], kernel.shape["hidden"]),
                       ("w2_with_router_weight", kernel.shape["hidden"], kernel.shape["intermediate"])):
        useful = source["mathematical_primitives"]["useful_w13_tensor_flops" if name == "w13" else "useful_w2_tensor_flops"]
        padded = 2 * m_blocks * block_m * n * k
        tensor_stages.append({"stage": name, "useful_tensor_flops": useful,
            "source_tensor_flops": padded, "padding_tensor_flops": padded - useful})
    tensor_work = {"live_rows": source["routed_rows"], "source_padded_rows": m_blocks * block_m,
        "source_block_m": block_m, "M8_uses_transposed_operands_without_extra_row_padding": True,
        "stages": tensor_stages, "actual_routing_or_compiled_provider_bound": False}
    matrix_demands = {stage["stage"]: stage["source_tensor_flops"] for stage in tensor_stages}
    dequant_stages = []
    for name, n, k in (("w13", 2 * kernel.shape["intermediate"], kernel.shape["hidden"]),
                       ("w2_with_router_weight", kernel.shape["hidden"], kernel.shape["intermediate"])):
        values = m_blocks * n * k
        dequant_stages.append({"stage": name, "weight_decode_values": values,
            "bf16_bias_multiply_values": values, "bf16_group_scale_multiply_values": values,
            "source_scale_decode_values": values // 4,
            "unique_logical_group_scale_uses": values // 32})
    dequant_work = {"declared_M_blocks": m_blocks, "stages": dequant_stages,
        "counts_are_source_sites_not_compiler_instructions": True, "added_global_tensor_bytes": 0,
        "mapped_resource_role": None, "native_issue_service_priced": False,
        "compiler_spill_or_actual_traffic_bound": False}
    weight_loads = []
    for name, n, k in (("w13", 2 * kernel.shape["intermediate"], kernel.shape["hidden"]),
                       ("w2_with_router_weight", kernel.shape["hidden"], kernel.shape["intermediate"])):
        weight_loads.append({"stage": name,
            "distinct_packed_parameter_bytes": active_experts * n * k // 2,
            "source_global_packed_weight_read_bytes": m_blocks * n * k // 2,
            "distinct_group_scale_parameter_bytes": active_experts * n * k // 32,
            "source_global_scale_read_bytes": m_blocks * n * k // 32})
    weight_load_work = {"declared_M_blocks": m_blocks, "declared_active_experts": active_experts,
        "stages": weight_loads, "source_global_visits_used_for_prediction": True,
        "projection": "source-global weight/scales reads; cache reuse and physical transaction amplification unmodeled",
        "physical_traffic_or_cache_outcomes_bound": False}
    stages = []
    for template in source["roofline_stage_templates"]:
        payload = template["nonweight_read_write_bytes"]
        weight_bytes = m_blocks * sum(template["weight_payload_per_active_expert_bytes"].values())
        stage_demand = dict(template["demand"])
        if template["stage"] in matrix_demands:
            stage_demand["compute_tensor"] = matrix_demands[template["stage"]]
        stages.append({**template, "demand": stage_demand, "read_write_bytes": {
            "read": (payload["read"] + weight_bytes + sm_count * template["read_write_bytes_per_sm"]["read"]
                     + m_blocks * template["metadata_read_bytes_per_active_m_block"] + template["metadata_read_bytes_per_stage"]),
            "write": payload["write"] + sm_count * template["read_write_bytes_per_sm"]["write"]}})
    demand = {role: sum(stage["demand"][role] for stage in stages) for role in stages[0]["demand"]}
    read_write = {access: sum(stage["read_write_bytes"][access] for stage in stages) for access in ("read", "write")}
    return {"stages": stages, "demand": demand, "read_write_bytes": read_write,
        "logical_bytes": sum(read_write.values()), "declared_active_experts": active_experts,
        "declared_active_m_blocks": m_blocks, "tensor_work": tensor_work, "dequant_work": dequant_work,
        "weight_load_work": weight_load_work,
        "routing_is_checkpoint_assignment": False, "price_composition": "sum_serial_stage_rooflines",
        "remaining_source_services": ["routing_integer_atomic_and_gemm_metadata_replay_services", "gemm_fp32_scratch",
                                      "weight_dequantization_and_compiler_services",
                                      "bf16_router_weight_multiply_conversion_and_rounding_service"],
        "scope": "serial source M-padded tensor FLOPs and live scalar/role-use bytes under declared routing; not full MoE source/native acceptance or a hardware latency bound"}


def _routed_experts_model(
        kernel: KernelSpec, hardware) -> Tuple[PredictionInput, float]:
    """Aggregate the pinned Marlin W4A16 two-GEMM MoE program.

    Packed weights, BF16 group scales, BF16 activations, SwiGLU materialization,
    and the final top-k reduction are counted directly from the typed shape and
    source-selected M block.  This path intentionally has no duration-derived
    correction or per-shape latency table.
    """

    if hardware.kernel_memory_model != "gpu_mshr":
        raise NotImplementedError(
            "routed-experts Marlin aggregate is modeled only on gpu_mshr "
            "GPU hardware")
    if (kernel.attributes["swiglu_limit"] is not None
            and kernel.attributes["expert_parallel_size"] == 1):
        work = dsv4_marlin_moe_roofline_work(kernel, hardware)
        total = work["logical_bytes"]
        demand = build_forward_demand(total, total, False, work["demand"])
        return build_aggregate_gpu_input(kernel, hardware, demand,
            single_launch=False,
            write_l2_bytes=work["read_write_bytes"]["write"],
            write_dram_bytes=work["read_write_bytes"]["write"],
            limitations=("v4_marlin_M_padded_tensor_live_scalar_serial_roofline_only",
                "declared_routing_not_checkpoint_assignment",
                "marlin_integer_atomic_metadata_consumer_scratch_unbound",
                "marlin_dequantization_compiler_and_provider_services_unbound",
                "bf16_router_weight_math_counted_packed_multiply_and_conversion_service_unpriced")), total
    # Two pinned Marlin MoE programs: the Kimi INT4 W4A16 aggregate (BF16
    # group scales) and the DeepSeek-V4 MXFP4 aggregate (E2M1 values with one
    # UE8M0 byte per 32-element group, vLLM 0.30
    # fused_moe/experts/marlin_moe.py with scalar type float4_e2m1f).
    scale_bytes_per_group = {
        "vllm_marlin_moe_w4a16_aggregate": 2,
        "vllm_marlin_moe_mxfp4_aggregate": 1,
    }
    if kernel.launch.algorithm not in scale_bytes_per_group:
        raise ValueError("routed_experts requires the pinned Marlin launch")
    expected_weight_dtype = {
        "vllm_marlin_moe_w4a16_aggregate": "int4",
        "vllm_marlin_moe_mxfp4_aggregate": "mxfp4",
    }[kernel.launch.algorithm]
    if kernel.dtype != "bf16":
        raise ValueError("routed_experts requires BF16 activations")
    if kernel.attributes["routed_weight_dtype"] != expected_weight_dtype:
        raise ValueError(
            f"{kernel.launch.algorithm} requires "
            f"{expected_weight_dtype} packed weights")
    group_size = int(kernel.attributes["weight_group_size"])
    if group_size != 32:
        raise ValueError("routed_experts requires group size 32")

    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import _bound_work
    source = _bound_work(kernel)
    tokens, topk, hidden, intermediate = (source['geometry'] if source is not None else
        tuple(int(kernel.shape[name]) for name in ("tokens", "topk", "hidden", "intermediate")))
    _, local_counts = _routing(kernel)
    routed_rows = sum(local_counts)
    expert_parallel_size = int(kernel.attributes["expert_parallel_size"])
    if expert_parallel_size == 1 and routed_rows != tokens * topk:
        raise ValueError("routed_experts local rows must conserve tokens*topk")
    if expert_parallel_size > 1 and routed_rows > tokens * topk:
        raise ValueError(
            "routed_experts local rows cannot exceed global tokens*topk")
    active_experts = sum(count > 0 for count in local_counts)
    if active_experts <= 0 and expert_parallel_size == 1:
        raise ValueError("routed_experts requires an active expert")
    tile_m, _, _ = _tile(kernel)
    padded_rows = sum(
        math.ceil(count / tile_m) * tile_m
        for count in local_counts if count > 0)
    launch_padded_rows = kernel.launch.parameters["padded_rows"]
    if (not launch_padded_rows.is_integer()
            or int(launch_padded_rows) != padded_rows):
        raise ValueError(
            "routed_experts launch padded_rows disagrees with routing")

    populated_blocks = padded_rows // tile_m
    if source is not None:
        traffic_source = source['routed_traffic']
        activation_read = float(traffic_source['activation_read'])
        output_write = float(traffic_source['output_write'])
        weight_bytes_per_expert = float(traffic_source['weight_per_expert'])
        weight_l2 = float(populated_blocks * weight_bytes_per_expert)
        weight_compulsory = float(traffic_source['weight_compulsory'])
    else:
        # Rank-local EP wrapper remains outside the current source domain.
        # Preserve its explicit supported aggregate until its producer and
        # remote-row workspace semantics are bound.
        activation_bytes = int(kernel.shape["dtype_bytes"])
        packed_weight_bytes_per_expert = 3.0 * hidden * intermediate * 4.0 / 8.0
        scale_bytes_per_expert = float(
            (2 * intermediate * (hidden // group_size) + hidden * (intermediate // group_size))
            * scale_bytes_per_group[kernel.launch.algorithm])
        weight_bytes_per_expert = packed_weight_bytes_per_expert + scale_bytes_per_expert
        weight_l2 = float(populated_blocks * weight_bytes_per_expert)
        weight_compulsory = float(active_experts * weight_bytes_per_expert)
        routing_bytes = float(routed_rows * (4 + 4))
        activation_read = float(routed_rows * (2 * hidden + 4 * intermediate + 2 * intermediate + 2 * hidden) + routing_bytes)
        output_write = float(routed_rows * (4 * intermediate + 2 * intermediate + 2 * hidden)
                             + tokens * hidden * activation_bytes)
    traffic = _GpuGroupedGemmTraffic(
        activation_l2_read_bytes=activation_read,
        weight_l2_read_bytes=weight_l2,
        routed_weight_l2_read_bytes=0.0,
        output_l2_write_bytes=output_write,
        activation_compulsory_read_bytes=activation_read,
        weight_compulsory_read_bytes=weight_compulsory,
        routed_weight_compulsory_read_bytes=0.0,
        activation_dram_read_bytes=activation_read,
        weight_dram_read_bytes=weight_l2,
        routed_weight_dram_read_bytes=0.0,
        output_dram_write_bytes=output_write,
    )
    l2_total = traffic.l2_total_bytes
    dram_bytes = traffic.dram_total_bytes
    validated_l2_miss_rate(dram_bytes, l2_total)

    tensor_flops = float(6 * padded_rows * hidden * intermediate)
    swiglu_elements = float(routed_rows * intermediate)
    reduction_elements = float(tokens * hidden * max(0, topk - 1))
    # marlin_moe.py uses apply_router_weight_on_input=False for this retained
    # source branch. W2 sets mul_topk_weights=True; marlin_template.h multiplies
    # each live BF16 output by its selected weight (__hmul2) before top-k sum.
    # Count scalar logical elements, not packed instructions or padded GEMM rows.
    router_scale_elements = float(routed_rows * hidden)
    flops = {
        "compute_tensor": tensor_flops,
        "compute_fma": 0.0,
        "compute_alu": 3.0 * swiglu_elements + router_scale_elements + reduction_elements,
        "compute_sfu": swiglu_elements,
    }
    if kernel.attributes["swiglu_limit"] is not None:
        # vLLM mxfp4.py -> make_mxfp4_moe_quant_config ->
        # ApplyMoEActivationConfig: gate upper clamp and up two-sided clamp,
        # EP-off has no expert_map, so apply_moe_activation dispatches to
        # CUDA silu_and_mul_with_clamp(..., alpha=1,beta=0). The source
        # retains alpha multiply and beta add, rounds SiLU to BF16, then
        # multiplies up. These runtime-parameter operations are counted
        # before compiler folding. Other EP projections are outside this
        # source-scoped correction; GEMM padding never adds live activation.
        if expert_parallel_size == 1:
            activation_groups = dsv4_marlin_moe_source_work(kernel)["activation_resource_groups"]
            flops["compute_fma"] = float(activation_groups["compute_fma"])
            flops["compute_alu"] = float(activation_groups["compute_alu"]) + router_scale_elements + reduction_elements
            flops["compute_sfu"] = float(activation_groups["compute_sfu"])
        else:
            flops["compute_fma"] = 3.0 * swiglu_elements
            flops["compute_alu"] = 3.0 * swiglu_elements + router_scale_elements + reduction_elements
            flops["compute_sfu"] = 2.0 * swiglu_elements
    demand = build_forward_demand(l2_total, dram_bytes, False, flops)
    eta, wave_efficiency, active_units = launch_wave_geometry(
        kernel, hardware)
    inp = PredictionInput(
        demand_per_resource=demand,
        eta=eta,
        wave_efficiency=wave_efficiency,
        active_units=active_units,
        sm_freq_hz=hardware.nominal_sm_freq_hz,
        dram_freq_hz=hardware.nominal_dram_freq_hz,
        grid_size=kernel.launch.grid_size,
        block_size=kernel.launch.block_size,
        launch_grid=kernel.launch.grid,
        launch_block=kernel.launch.block,
        variant=kernel.variant,
        mem_model="gpu_mshr",
        compute_demands=(),
        memory_paths=(),
        pipeline_plan=None,
        launch_task_kind="generic",
        include_dispatch_overhead=True,
        dram_capacity_multiplier=hardware.dram_protocol_efficiency_l1cached,
        support_level="aggregate_only",
        limitations=gpu_partial_limitations(
            hardware,
            "marlin_w4a16_physical_kernels_aggregated",
            "marlin_w4a16_worker_assignment_unavailable",
            "marlin_w4a16_l2_residency_order_unavailable",
            "marlin_w2_router_weight_scalar_math_not_packed_instruction_counts",
            "moe_gather_service_class_not_separated",
            "production_duration_calibration_not_used",
        ),
    )
    structured = attach_structured_contract(
        inp,
        hardware,
        transaction_bytes=None,
        path_name="global_memory",
        source_producers_per_unit=gpu_memory_source(hardware)[0],
        independent_requests_per_producer=gpu_memory_source(hardware)[1],
        frontend_rate_per_unit_s=None,
    )
    structured = _split_gpu_grouped_gemm_memory_paths(
        structured, traffic)
    if kernel.attributes["swiglu_limit"] is not None:
        structured = dataclasses.replace(structured,
            limitations=structured.limitations + (
                "clamped_mxfp4_routed_activation_roofline_only",
                "live_clamp_silu_math_not_compiled_instruction_counts",
                "actual_backend_and_clamped_activation_fusion_services_unbound"))
    return structured, traffic.compulsory_bytes


# wp11_moe_fp8: vLLM 0.24 FP8 block-quantized Triton grouped GEMM (H200).
_FP8_BLOCK_ALGORITHM_PREFIX = "vllm_triton_fused_moe_fp8_block128"
_FP8_BLOCK_SOURCE_ALGORITHM_PREFIXES = (
    "vllm_0_27_1_sm90_fp8_block128_swap_ab",
    "vllm_0_27_1_sm90_fp8_block128",
    "vllm_0_30_sm90_fp8_block128_swap_ab",
    "vllm_0_30_sm90_fp8_block128",
)
_FP8_BLOCK_SIZE = 128
_FP8_SCALE_BYTES = 4


# SGLang 0.5.12's own fused_moe_kernel (H200 launch selector): always
# aligned (moe_align_block_size), the _down configs read A and B via TMA.
_SGLANG_FP8_BLOCK_ALGORITHM_PREFIX = "sglang_triton_fused_moe_fp8_block128"


def _is_fp8_block_launch(kernel: KernelSpec) -> bool:
    return kernel.launch.algorithm.startswith(
        (_FP8_BLOCK_ALGORITHM_PREFIX, _SGLANG_FP8_BLOCK_ALGORITHM_PREFIX,
         *_FP8_BLOCK_SOURCE_ALGORITHM_PREFIXES))


def _is_sglang_fp8_block_launch(kernel: KernelSpec) -> bool:
    return kernel.launch.algorithm.startswith(
        _SGLANG_FP8_BLOCK_ALGORITHM_PREFIX)


def _sglang_fp8_block_uses_tma(kernel: KernelSpec) -> bool:
    variant = kernel.variant.lower()
    if kernel.launch.algorithm == (
            f"{_SGLANG_FP8_BLOCK_ALGORITHM_PREFIX}_aligned_tma_{variant}"):
        return True
    if kernel.launch.algorithm == (
            f"{_SGLANG_FP8_BLOCK_ALGORITHM_PREFIX}_aligned_{variant}"):
        return False
    raise ValueError(
        "SGLang FP8 block FUSED_MOE algorithm must name its aligned "
        f"{variant} program: {kernel.launch.algorithm!r}")


def _fp8_block_assignment(kernel: KernelSpec) -> str:
    if _is_sglang_fp8_block_launch(kernel):
        _sglang_fp8_block_uses_tma(kernel)
        return "aligned"
    variant = kernel.variant.lower()
    for prefix in (_FP8_BLOCK_ALGORITHM_PREFIX,
            *_FP8_BLOCK_SOURCE_ALGORITHM_PREFIXES):
        for assignment in ("naive", "aligned"):
            if kernel.launch.algorithm == f"{prefix}_{assignment}_{variant}":
                return assignment
    raise ValueError(
        "FP8 block FUSED_MOE algorithm must name the naive or aligned "
        f"{variant} source program: {kernel.launch.algorithm!r}")


def _fp8_block_counts(kernel: KernelSpec) -> Tuple[Tuple[int, ...], int]:
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe_fp8 import fp8_fused_kernel_counts
    return fp8_fused_kernel_counts(kernel)


def _fp8_block_launch_invariants(kernel):
    """Validate launch facts that do not depend on any measured mechanism row.

    Source program identity, CTA thread count, complete tile/shape geometry
    and the grid's fixed relationship to the expanded-row schedule are
    properties of the launch itself; a malformed value is a broken contract
    and must raise regardless of whether the hardware family carries the
    matching mechanism row. Only the missing row is a measured-pipeline
    gap. Routing conservation and EP scope are kernel-owned and validated
    by the traffic owner.
    """
    if not _is_fp8_block_launch(kernel):
        raise ValueError(
            "FP8 block FUSED_MOE requires its source algorithm identity")
    _fp8_block_assignment(kernel)
    parameters = kernel.launch.parameters
    warps, stages = (
        int(parameters[name]) for name in ("num_warps", "num_stages"))
    if kernel.launch.block_size != 32 * warps:
        raise ValueError(
            "FP8 block FUSED_MOE block must equal 32 x num_warps")
    variant, _, projection_k, projection_n = _projection(kernel)
    tile_m, tile_n, tile_k = _tile(kernel)
    sglang = _is_sglang_fp8_block_launch(kernel)
    allowed_tile_k = (64, _FP8_BLOCK_SIZE) if sglang else (_FP8_BLOCK_SIZE,)
    if tile_k not in allowed_tile_k or projection_k % _FP8_BLOCK_SIZE:
        raise ValueError(
            "FP8 block FUSED_MOE requires complete 128-wide K blocks")
    if projection_n % _FP8_BLOCK_SIZE:
        raise ValueError(
            "FP8 block FUSED_MOE requires complete 128-wide N blocks")
    local_counts, kernel_topk = _fp8_block_counts(kernel)
    routed_rows = sum(local_counts)
    if kernel.attributes["expert_parallel_size"] > 1:
        # fused_experts_impl passes ignore_invalid_experts=True to the
        # alignment kernel; only locally owned expert rows enter the K loop.
        if (not kernel.launch.algorithm.startswith(_FP8_BLOCK_SOURCE_ALGORITHM_PREFIXES)
                or _fp8_block_assignment(kernel) != "aligned"
                or "expert_parallel_size" not in parameters
                or parameters["expert_parallel_size"] != kernel.attributes["expert_parallel_size"]):
            raise NotImplementedError("FP8 expert-map tiles require the aligned vLLM0.30 source launch")
        global_counts, _ = _routing(kernel)
        owned = frozenset(kernel.attributes["owned_experts"])
        if any(count > kernel.shape["tokens"] for count in global_counts):
            raise ValueError("FP8 expert-map routing requires distinct top-k experts per token")
        if (sum(global_counts) != int(kernel.shape["tokens"]) * kernel_topk
                or local_counts != tuple(count if i in owned else 0 for i, count in enumerate(global_counts))):
            raise ValueError("FP8 expert-map routing must preserve the rank's exact share of token assignments")
    elif routed_rows != int(kernel.shape["tokens"]) * kernel_topk:
        raise ValueError("FP8 block FUSED_MOE routing does not conserve tokens * topk")
    if _fp8_block_assignment(kernel) == "naive":
        populated_m_tiles = routed_rows
    else:
        populated_m_tiles = sum(
            math.ceil(count / tile_m) for count in local_counts if count > 0)
    # The grid must be a whole multiple of the N-tile count, its M-tile
    # factor must reproduce the padded_rows schedule, and the grid must
    # cover every populated M tile the routing actually produces. These
    # are launch-owned facts: they hold for every source algorithm the
    # launch can name, so a violation is a broken contract regardless of
    # whether the hardware family carries the matching mechanism row.
    n_tiles = math.ceil(projection_n / tile_n)
    grid_m_tiles, remainder = divmod(kernel.launch.grid_size, n_tiles)
    expanded_m_tiles = math.ceil(int(parameters["padded_rows"]) / tile_m)
    if remainder or grid_m_tiles != expanded_m_tiles:
        raise ValueError(
            "FP8 block FUSED_MOE grid disagrees with its expanded rows")
    if populated_m_tiles > grid_m_tiles:
        raise ValueError(
            "FP8 block FUSED_MOE populated tiles exceed the launch grid")
    return tile_m, tile_n, tile_k, warps, stages


def _fp8_block_tile_program(kernel, family):
    """Resolve the measured FP8 tile-program name for this launch.

    vLLM 0.30 SM90 launches use the native ``bm*_bn*_bk*_w*_s*`` program
    whenever the family carries it; the measured SGLang BN64 row is the
    fallback only when the native program has no mechanism. SGLang launches
    always resolve through their own algorithm prefix. The same mapping
    feeds support-reason checks, stage pricing and launch selection, so a
    hardware family with only the native row is never rewritten onto the
    SGLang row it does not carry.
    """
    tile_m, tile_n, tile_k, warps, stages = _fp8_block_launch_invariants(kernel)
    if kernel.launch.algorithm.startswith(_FP8_BLOCK_SOURCE_ALGORITHM_PREFIXES):
        return sm90_fp8_tile_program(tile_m, tile_n, tile_k, warps, stages, family)
    program = f"bm{tile_m}_bn{tile_n}_bk{tile_k}_w{warps}_s{stages}"
    if _is_sglang_fp8_block_launch(kernel):
        prefix = "sgl_tma_" if _sglang_fp8_block_uses_tma(kernel) else "sgl_"
        return prefix + program
    return program


def fp8_block_tile_support_reason(kernel: KernelSpec, hardware):
    """Return only the measured-pipeline gap; malformed launches still fail."""
    family = hardware.grouped_gemm_fp8_block_tile_pipelines
    program = _fp8_block_tile_program(kernel, family)
    if family is None or program not in family:
        return ("FP8 block FUSED_MOE tile program has no measured pipeline "
                f"mechanism on {hardware.hardware_id}: {program}")
    row = family[program]
    if kernel.launch.block_size != row["threads_per_cta"]:
        raise ValueError("FP8 block FUSED_MOE block disagrees with its program")
    if (int(kernel.launch.parameters["dynamic_shared_memory_bytes"])
            != row["dynamic_shared_memory_bytes_per_cta"]):
        raise ValueError(
            "FP8 block FUSED_MOE shared memory disagrees with its program")
    return None


def _fp8_block_tile_pipeline(kernel: KernelSpec, hardware):
    """Return the measured FP8 tile-program row selected by the launch."""
    reason = fp8_block_tile_support_reason(kernel, hardware)
    if reason is not None:
        raise NotImplementedError(reason)
    program = _fp8_block_tile_program(
        kernel, hardware.grouped_gemm_fp8_block_tile_pipelines)
    return program, hardware.grouped_gemm_fp8_block_tile_pipelines[program]


def _fp8_block_traffic(kernel: KernelSpec) -> Tuple[_GpuGroupedGemmTraffic, int]:
    """Source-derived FP8 block grouped-GEMM hierarchy traffic.

    ``fused_moe_kernel`` with ``use_fp8_w8a8`` and a [128, 128] block loads,
    per K block of every populated program, the valid FP8 A rows (one byte),
    the complete FP8 B panel (the N coordinate wraps, it is not masked), one
    FP32 per-token-group A scale per valid row and one FP32 B block scale
    per distinct ``offs_bn // 128`` group. SGLang BN256 spans two groups.
    The naive assignment gives every route its own M tile with one valid
    row; the aligned assignment packs each expert's routes into
    ``ceil(rows / BLOCK_SIZE_M)`` tiles.  W2 loads one FP32 router weight
    per valid row after its K loop (source routed-weight marker).  The BF16
    output is masked to real rows and columns.  DRAM carries the unique
    compulsory bytes; no cross-call residency is assumed.
    Returns the traffic and the populated M-tile count.
    """

    variant, source_rows, projection_k, projection_n = _projection(kernel)
    global_counts, local_counts = _routing(kernel)
    if kernel.attributes["expert_parallel_size"] == 1 and global_counts != local_counts:
        raise ValueError(
            "FP8 block FUSED_MOE without EP must own every routed row")
    sglang = _is_sglang_fp8_block_launch(kernel)
    # Validate launch geometry even when no timing service is selected.
    tile_m, tile_n, tile_k, _, _ = _fp8_block_launch_invariants(kernel)
    local_counts, kernel_topk = _fp8_block_counts(kernel)
    routed_rows = sum(local_counts)
    assignment = _fp8_block_assignment(kernel)
    if assignment == "naive":
        populated_m_tiles = routed_rows
    else:
        populated_m_tiles = sum(
            math.ceil(count / tile_m) for count in local_counts if count > 0)
    n_tiles = math.ceil(projection_n / tile_n)
    k_blocks = projection_k // _FP8_BLOCK_SIZE
    k_rounds = projection_k // tile_k
    active_experts = sum(1 for count in local_counts if count > 0)
    # A TMA descriptor load (SGLang _down) moves the whole BLOCK_SIZE_M x
    # BLOCK_SIZE_K box of the expert-sorted A, padding rows included.
    tma_a = sglang and _sglang_fp8_block_uses_tma(kernel)
    loaded_a_rows = populated_m_tiles * tile_m if tma_a else routed_rows
    # TMA loads every row of its payload box. Scalar scale loads retain
    # token_mask, so padding must not become an FP32 scale request.
    activation_l2 = float(
        (loaded_a_rows * projection_k
         + routed_rows * k_rounds * _FP8_SCALE_BYTES) * n_tiles)
    # SGLang BN256 spans two distinct 128-column scale blocks; BN64/128
    # references one. Repeated lanes are not distinct payload bytes.
    scale_blocks_per_n_tile = max(1, tile_n // _FP8_BLOCK_SIZE)
    weight_l2 = float(
        populated_m_tiles * n_tiles
        * (projection_k * tile_n
           + k_rounds * scale_blocks_per_n_tile * _FP8_SCALE_BYTES))
    if variant == "w1":
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import rank_input_rows_lower_bound
        unique_source_rows = (source_rows if kernel.attributes["expert_parallel_size"] == 1
            else rank_input_rows_lower_bound(source_rows, kernel_topk, global_counts, local_counts))
    elif variant == "w2":
        unique_source_rows = loaded_a_rows
    else:
        raise AssertionError(f"unexpected FUSED_MOE variant: {variant!r}")
    # BK64 reads a group scale twice at L2 request level, but the caller
    # materializes one FP32 value per 128-wide group. TMA padding likewise
    # does not add valid scale cells to the compulsory operand interface.
    unique_scale_rows = unique_source_rows if variant == "w1" else routed_rows
    activation_compulsory = float(
        unique_source_rows * projection_k
        + unique_scale_rows * k_blocks * _FP8_SCALE_BYTES)
    weight_compulsory = float(
        active_experts
        * (projection_k * projection_n
           + (projection_n // _FP8_BLOCK_SIZE) * k_blocks * _FP8_SCALE_BYTES))
    routed_weight_l2, routed_weight_compulsory = (
        _source_routed_weight_read_traffic(
            kernel, routed_rows=float(routed_rows), n_tiles=n_tiles))
    output_bytes = float(
        routed_rows * projection_n * int(kernel.shape["dtype_bytes"]))
    traffic = _GpuGroupedGemmTraffic(
        activation_l2_read_bytes=activation_l2,
        weight_l2_read_bytes=weight_l2,
        routed_weight_l2_read_bytes=routed_weight_l2,
        output_l2_write_bytes=output_bytes,
        activation_compulsory_read_bytes=activation_compulsory,
        weight_compulsory_read_bytes=weight_compulsory,
        routed_weight_compulsory_read_bytes=routed_weight_compulsory,
        activation_dram_read_bytes=activation_compulsory,
        weight_dram_read_bytes=weight_compulsory,
        routed_weight_dram_read_bytes=routed_weight_compulsory,
        output_dram_write_bytes=output_bytes,
    )
    validated_l2_miss_rate(traffic.dram_total_bytes, traffic.l2_total_bytes)
    return traffic, populated_m_tiles


def fp8_block_traffic_diagnostics(kernel: KernelSpec):
    """Expose the predictor's physical traffic and active/empty CTA geometry."""
    traffic, populated_m_tiles = _fp8_block_traffic(kernel)
    variant, _, _, projection_n = _projection(kernel)
    n_tiles = math.ceil(projection_n / _tile(kernel)[1])
    active_ctas = populated_m_tiles * n_tiles
    return {
        "traffic_bytes": dataclasses.asdict(traffic),
        "l2_total_bytes": traffic.l2_total_bytes,
        "dram_total_bytes": traffic.dram_total_bytes,
        "compulsory_bytes": traffic.compulsory_bytes,
        "populated_m_tiles": populated_m_tiles,
        "active_ctas": active_ctas,
        "empty_ctas": kernel.launch.grid_size - active_ctas,
    }


def _glm_fp8_naive_sm90_program(kernel, hardware):
    """Triton 3.7.1 E256 TP8/TP4 small-row specializations on SM90.

    At T=1..6 the compiler issues eight warp FP16 MMA.16816 instructions
    per K panel with four warps. BN32 pads M=8 to 16. With BN64 vLLM
    swaps A/B to compute the transposed 64x8 tile. The selected 4/5
    Triton stages allocate respectively 3/4 shared A/B panels.
    """
    intermediate = kernel.shape["intermediate"]
    tokens = kernel.shape["tokens"]
    if (not hardware.supports_source_contract("bf16_fp8_expert_source_launch_binding")
            or (kernel.shape["experts"], kernel.shape["topk"]) != (256, 8)):
        return False
    if kernel.shape["hidden"] == 7168:
        # V3 has the same SM90 instructions at one and two rows. The
        # absent W1 router pointer shifts argument offsets by eight bytes.
        return (tokens in (1, 2) and intermediate == 256
            and SOURCE_FUSED_MOE_W2_ROUTED_WEIGHT_PROGRAM_PARAMETER in kernel.launch.parameters
            and kernel.launch.algorithm == f"vllm_0_27_1_sm90_fp8_block128_naive_{kernel.variant}"
            and _fp8_block_launch_invariants(kernel) == (8, 32, 128, 4, 3 + tokens))
    if kernel.shape["hidden"] != 6144:
        return False
    if intermediate == 512 and tokens == 1:
        tn, stages = 64, 4
    elif intermediate == 256 and 1 <= tokens <= 6:
        tn, stages = (32, 4) if tokens == 1 else (32, 5) if tokens <= 3 else (64, 4)
    else:
        return False
    variant = "fp8_block128_swap_ab" if tn == 64 else "fp8_block128"
    return (SOURCE_FUSED_MOE_W2_ROUTED_WEIGHT_PROGRAM_PARAMETER in kernel.launch.parameters
            and kernel.launch.algorithm == f"vllm_0_30_sm90_{variant}_naive_{kernel.variant}"
            and _fp8_block_launch_invariants(kernel) == (8, tn, 128, 4, stages))


def _glm_w1_panel_intervals(inp, service):
    """Earliest B refill and backedge from the SM90 M8/N32/K128 W1 listing.

    The constants are encoded warp issue distances in SM cycles. Shared and
    scalar responses overlap intervening instructions. The eight HMMA.16816
    instructions accumulate into one fragment. Independent warp work can
    occupy the same issue port while a dependency is outstanding.
    """
    cycle = 1.0 / inp.sm_freq_hz
    hmma = service["dependent_hmma_ns"] * 1e-9
    # First pair issues at cycles 25 and 29. Both are used by cycle 34.
    both_ready = max(34 * cycle, 25 * cycle + service["first_shared_pair_ns"] * 1e-9)
    mma1 = both_ready + 10 * cycle
    mma2 = mma1 + max(24 * cycle, hmma)
    b_read = mma2 + cycle
    mma3 = max(b_read + 23 * cycle, mma2 + hmma)
    a_read = mma3 + cycle
    mma4 = max(a_read + 23 * cycle, mma3 + hmma)
    b_use = max(mma4 + 7 * cycle, b_read + service["later_shared_b_ns"] * 1e-9)
    a_use = max(b_use + 4 * cycle, a_read + service["later_shared_a_ns"] * 1e-9)
    mma5 = max(a_use + 14 * cycle, mma4 + hmma)
    scale_read = mma5 + 16 * cycle
    mma6 = max(scale_read + 31 * cycle, mma5 + hmma)
    mma7 = mma6 + max(24 * cycle, hmma)
    mma8 = mma7 + max(29 * cycle, hmma)
    refill = mma8 + 31 * cycle
    scale_use = max(refill + 17 * cycle, scale_read + service["broadcast_scale_ns"] * 1e-9, mma8 + hmma)
    return refill, scale_use + 13 * cycle - refill


@lru_cache(maxsize=8)
def _glm_w1_issue_path(program, slot_ns, warps, panels):
    """Compile the oldest-ready warp schedule to counts on its limiting path.

    Each subpartition sees one warp from every four-warp CTA. A ready older
    warp wins a tie. Independent conversion and matrix probes resolve this
    ordering at full occupancy. The cache holds instruction/dependency counts
    only, with every physical service and the source program in the key.
    """
    times, edges = [0.0], [(0, 0, 0)]

    def advance(parent, service, count=1):
        times.append(times[parent] + count * slot_ns[service])
        edges.append((parent, service, count))
        return len(times) - 1

    repetitions = program * panels
    pc = [0] * warps
    warp_ready = [0] * warps
    last_matrix = [0] * warps
    barriers = [[0] * 6 for _ in range(warps)]
    ports = [0] * 4
    next_issue = 0
    # Numeric tags denote the scheduler, conversion, Tensor and barrier ports.
    for _ in range(len(repetitions) * warps):
        earliest = math.inf
        for warp in range(warps):
            if pc[warp] == len(repetitions):
                continue
            port = repetitions[pc[warp]][1]
            event = max(next_issue, warp_ready[warp], ports[port], key=times.__getitem__)
            if times[event] < earliest:
                chosen, issue, earliest = warp, event, times[event]
                if event == next_issue:
                    break

        pos = pc[chosen]
        distance, port, _, write, read, latency, _ = repetitions[pos]
        if port:
            ports[port] = advance(issue, port)
        if port == 2:
            last_matrix[chosen] = advance(issue, 4)
        if write < 6:
            barriers[chosen][write] = advance(issue, latency) if latency else issue
        if read < 6:
            # A source-register release is known only as far as its issued copy.
            barriers[chosen][read] = issue
        available = advance(issue, 0, distance)
        next_issue = advance(issue, 0)
        pc[chosen] += 1
        if pc[chosen] < len(repetitions):
            upcoming = repetitions[pc[chosen]]
            for slot in upcoming[2]:
                if times[barriers[chosen][slot]] > times[available]:
                    available = barriers[chosen][slot]
            if upcoming[6] and times[last_matrix[chosen]] > times[available]:
                available = last_matrix[chosen]
        warp_ready[chosen] = available
    path = max(warp_ready, key=times.__getitem__)
    counts = [0] * len(slot_ns)
    while path:
        path, service, count = edges[path]
        counts[service] += count
    return tuple(counts)


def _glm_w1_compact_loop_ns(hardware, service, residents, panels):
    record = hardware.fp8_concurrent_admission
    if record is None or residents != 10:
        raise ValueError("concentrated H200 W1 requires its 10-workgroup source and hardware reference")
    program, throughput_ns, _, active_sm_clock_hz, _ = record
    slots = (1e9 / active_sm_clock_hz, *throughput_ns,
             service["dependent_hmma_ns"], service["first_shared_pair_ns"],
             service["later_shared_a_ns"], service["later_shared_b_ns"], service["broadcast_scale_ns"])
    path = _glm_w1_issue_path(program, slots, residents, panels)
    return math.fsum(n * ns for n, ns in zip(path, slots, strict=True))


def _glm_fp8_ctas_per_sm(kernel, hardware):
    tm, tn, tk, warps, stages = _fp8_block_launch_invariants(kernel)
    slots = stages - 1
    # cuobjdump reports 1024 static shared bytes and the following register
    # footprints for the CUDA contiguous-tensor specializations.
    registers = 56 if tn == 64 else (48 if kernel.variant == "w1" else 47)
    unit = hardware.register_allocation_unit_per_warp
    reg_per_warp = math.ceil(registers * 32 / unit) * unit
    return min(hardware.max_blocks_per_unit, hardware.max_regs_per_unit // (warps * reg_per_warp),
        hardware.max_smem_per_unit_bytes // (1024 + slots * (tm + tn) * tk),
        hardware.max_warps_per_unit // 4, hardware.max_threads_per_unit // 128)


@dataclass(frozen=True)
class _GlmFp8PanelWork:
    """Static SM90 instructions and shared bytes per CTA, before scheduling."""
    compiled_loop: bool
    w1_refill: bool
    w2_program: bool
    loop_instructions: int
    entry_instructions: int
    pack_instructions: int
    issue_per_cta: int
    ingress_bytes: int
    read_bytes: int
    relayout_bytes: int

    @property
    def shared_per_cta(self):
        return self.ingress_bytes + self.read_bytes + self.relayout_bytes

    def apply(self, inp, tasks, warps):
        issue_work = float(self.issue_per_cta * tasks * warps)
        demand = dict(inp.demand_per_resource, warp_issue=issue_work)
        if self.compiled_loop:
            demand["smem"] = float(self.shared_per_cta * tasks)
        return dataclasses.replace(inp, demand_per_resource=demand,
            compute_demands=(*inp.compute_demands, ComputeDemand("warp_issue", issue_work, 1.0, 1.0)))


def _glm_fp8_panel_work(kernel, tasks, k_panels):
    routed = kernel.variant == "w2"
    tm, tn, tk, warps, stages = _fp8_block_launch_invariants(kernel)
    slots = stages - 1
    # The row-count specialization controls argument divisibility in Triton.
    # Both two-row TP8 programs share the compiled loop and issue distances.
    compiled_loop = kernel.shape["tokens"] == 2 and (tm, tn, tk, warps, stages) == (8, 32, 128, 4, 5)
    w1_refill = compiled_loop and not routed and tasks == kernel.launch.grid_size == 256
    w2_program = compiled_loop and routed and tasks == kernel.launch.grid_size == 16 * (kernel.shape["hidden"] // tn)
    # The two C2 cubins have 124 unpredicated, non-NOP loop instructions
    # per warp, including conversion, MMA and the async copy instructions.
    # Each output pack has one more instruction per warp.
    loop_instructions = 124 if compiled_loop else (48 if tn == 64 else 32)
    pack_instructions = 1 if compiled_loop else 0
    entry_instructions = 238 if w1_refill else 0
    # The populated two-panel W2 executes a much larger fixed program around
    # the K loop. Count the unpredicated instructions of its positive-dimension
    # path once per CTA, including the packed store. See H200 GLM W2 in decisions.
    if w2_program:
        entry_instructions, pack_instructions = 237, 6
    issue_per_cta = entry_instructions + loop_instructions * k_panels + pack_instructions
    if w2_program:
        issue_per_cta += 116 + 12 + 22 + 10
    ingress_bytes = read_bytes = relayout_bytes = 0
    if compiled_loop:
        # One LDGSTS.64 and two LDGSTS.128 per thread write a panel even
        # on the zero-fill path. The four prologue copies and the K loop
        # copies use the same ring. Four LDSM.x4 read 16 bytes per thread
        # per instruction. STSM.x1 and LDSM.x1 relay the packed BF16 output.
        ingress_bytes = (8 + 2 * 16) * kernel.launch.block_size * (k_panels + slots)
        read_bytes = 4 * 16 * kernel.launch.block_size * k_panels
        relayout_bytes = 2 * 4 * kernel.launch.block_size
    return _GlmFp8PanelWork(compiled_loop, w1_refill, w2_program, loop_instructions,
        entry_instructions, pack_instructions, issue_per_cta, ingress_bytes, read_bytes, relayout_bytes)


def _glm_w1_timing_gap(hardware):
    if hardware.fp8_warp_panel_readiness is None:
        return "H200 FP8 W1 requires scheduling.fp8_warp_panel_readiness"
    if hardware.fp8_concurrent_admission is None:
        return "H200 FP8 W1 requires scheduling.fp8_concurrent_admission"
    return None


def fp8_expert_timing_gap(kernel, hardware):
    # The explicit expert-map launch has already passed geometry and routing
    # checks. A rank with no assignments exits before the first K panel.
    if kernel.attributes["expert_parallel_size"] > 1 and not any(_fp8_block_counts(kernel)[0]):
        return None
    if not _glm_fp8_naive_sm90_program(kernel, hardware):
        return fp8_block_tile_support_reason(kernel, hardware)
    _, _, k, n = _projection(kernel)
    _, tn, tk = _tile(kernel)
    tasks = sum(_fp8_block_counts(kernel)[0]) * math.ceil(n / tn)
    if _glm_fp8_panel_work(kernel, tasks, k // tk).w1_refill:
        return _glm_w1_timing_gap(hardware)
    return None


def _glm_fp8_naive_operand_pipeline(inp, kernel, hardware, tasks, k_panels):
    """Schedule the compiled E4M3 unpack, warp MMA, scale accumulation and store."""
    activation, weights, *tail = inp.memory_paths
    if (activation.name, weights.name) != ("activation_read", "weight_read"):
        raise ValueError("FP8 operands require distinct activation and weight paths")
    operand = merge_operand_read_paths((activation, weights))
    output = tail[-1]
    if output.name != "output_write":
        raise ValueError("FP8 decode requires a BF16 writeback")
    routed = kernel.variant == "w2"
    if tuple(path.name for path in tail[:-1]) != (("routed_weight_read",) if routed else ()):
        raise ValueError("W2 requires its post-accumulator router weight")
    tm, tn, _, warps, stages = _fp8_block_launch_invariants(kernel)
    slots = stages - 1
    work = _glm_fp8_panel_work(kernel, tasks, k_panels)
    if work.w1_refill:
        gap = _glm_w1_timing_gap(hardware)
        if gap is not None:
            raise NotImplementedError(gap)
        service = hardware.fp8_warp_panel_readiness
        admission = hardware.fp8_concurrent_admission
        _, _, initial_payload_ns, active_sm_clock_hz, scale_sector = admission
        inp = dataclasses.replace(inp, sm_freq_hz=active_sm_clock_hz)
        refill_s, suffix_s = _glm_w1_panel_intervals(inp, service)
        # Each CTA advances one FP32 scale per K panel. A whole number of
        # aligned 32-byte sectors is known for the retained decode class.
        # Resolve each dependency before averaging its exposed tail. The four
        # prefetch slots cover the independent steady B group return here.
        if ("shared_expert_quantizer_in_flight" not in kernel.attributes
                and kernel.shape["hidden"] == 6144 and k_panels == 48):
            _, first_word_s = _glm_w1_panel_intervals(
                inp, {**service, "broadcast_scale_ns": scale_sector["first_word"]})
            _, remaining_word_s = _glm_w1_panel_intervals(
                inp, {**service, "broadcast_scale_ns": scale_sector["remaining_word"]})
            suffix_s = (first_word_s + 7 * remaining_word_s) / 8
    residents = _glm_fp8_ctas_per_sm(kernel, hardware)
    inp = dataclasses.replace(inp, memory_paths=(operand, *tail))
    inp = attach_recurrent_matmul_pipeline(inp, hardware, task_count=tasks, k_tiles=k_panels,
        buffer_slots=slots, read_path_name=operand.name, write_path_name=output.name,
        resident_ctas_per_unit=residents)
    inp = work.apply(inp, tasks, warps)
    demand = inp.demand_per_resource
    issue_per_cta = work.issue_per_cta
    frac = 1.0 / (tasks * k_panels)
    loop_issue_fraction = work.loop_instructions / (tasks * issue_per_cta)

    def w2_issue(name, instructions, cycles, **ordering):
        return PipelineStageDemand(name, "compute:warp_issue",
            instructions / (tasks * issue_per_cta),
            compute_completion_floor_s=cycles / inp.sm_freq_hz, **ordering)
    routed_flops = tasks * tm * tn if routed else 0
    routed_fraction = routed_flops / demand["compute_fma"]
    programs = []
    for program in inp.pipeline_plan.tasks:
        patterns = []
        for pattern in program.patterns:
            new_tasks = []
            for task in pattern.tasks[:-1]:
                load, matrix = task.stages
                scale = PipelineStageDemand("scaled_accumulation", "compute:compute_fma", (1.0 - routed_fraction) * frac)
                if work.compiled_loop:
                    # Average the prologue traffic across K. Deposit and
                    # ingress overlap. LDSM, issue and Tensor service then
                    # overlap within the panel as separate capacity bounds.
                    deposit = PipelineStageDemand("operand_shared_ingress", "resource:smem",
                        work.ingress_bytes / work.shared_per_cta * frac, predecessors=(),
                        start_predecessors=("operand_load",))
                    ready = ("operand_load", "operand_shared_ingress")
                    read = PipelineStageDemand("operand_shared_read", "resource:smem",
                        work.read_bytes / work.shared_per_cta * frac, predecessors=ready)
                    issue = PipelineStageDemand("compiled_loop_issue", "compute:warp_issue",
                        loop_issue_fraction, predecessors=ready)
                    matrix = dataclasses.replace(matrix, predecessors=ready)
                    scale = dataclasses.replace(scale,
                        predecessors=("operand_shared_read", "compiled_loop_issue", "matrix"))
                    if work.w1_refill:
                        # SM90 W1 loop PCs 1ad0..2200 precede the first B
                        # refill at 2210. The 2210..22e0 suffix contains the
                        # second B copy, scale uses and the loop backedge.
                        # Both intervals are compiled single-warp issue
                        # floors. Independent warps can use the issue ports.
                        previous = ("compute:compute_fma",)
                        issue = dataclasses.replace(issue, name="before_weight_refill",
                            work_fraction=111 / (tasks * issue_per_cta),
                            prior_resources=previous,
                            compute_completion_floor_s=refill_s)
                        suffix = PipelineStageDemand("weight_refill_to_backedge", "compute:warp_issue",
                            13 / (tasks * issue_per_cta), predecessors=("before_weight_refill",),
                            compute_completion_floor_s=suffix_s)
                        read = dataclasses.replace(read, prior_resources=previous)
                        matrix = dataclasses.replace(matrix, prior_resources=previous)
                        scale = dataclasses.replace(scale, predecessors=(
                            "operand_shared_read", "weight_refill_to_backedge", "matrix"))
                        panel = (load, deposit, read, issue, matrix, suffix, scale)
                        if task is pattern.tasks[0]:
                            # Executed uniform prefix up to the first async copy
                            # (0x1310), excluding untaken branches and calls.
                            entry = PipelineStageDemand("w1_entry_issue", "compute:warp_issue",
                                work.entry_instructions / (tasks * issue_per_cta), predecessors=(),
                                compute_completion_floor_s=840 / inp.sm_freq_hz)
                            # The first two committed groups carry A and B. Their cold
                            # payload progresses alongside the structured byte service.
                            first_ready = PipelineStageDemand("first_copy_ready",
                                "mechanism:w1_initial_async_payload", None, predecessors=("w1_entry_issue",),
                                absolute_duration_s=initial_payload_ns * 1e-9)
                            ready = (*ready, "first_copy_ready")
                            panel = (entry, dataclasses.replace(load, predecessors=("w1_entry_issue",)),
                                deposit, first_ready, dataclasses.replace(read, predecessors=ready),
                                dataclasses.replace(issue, predecessors=ready), dataclasses.replace(matrix, predecessors=ready),
                                suffix, scale)
                    elif work.w2_program:
                        # 0000..1310 precedes all asynchronous copies. The
                        # 1310..1af0 setup can run while those copies are live.
                        issue = dataclasses.replace(issue, compute_completion_floor_s=304 / inp.sm_freq_hz)
                        panel = (load, deposit, read, issue, matrix, scale)
                        if task is pattern.tasks[0]:
                            entry = w2_issue("w2_entry_issue", 237, 825, predecessors=())
                            setup = w2_issue("w2_copy_setup", 116, 207,
                                predecessors=(), start_predecessors=("operand_load",))
                            consumers = tuple(dataclasses.replace(stage,
                                predecessors=(*ready, "w2_copy_setup")) for stage in (read, issue, matrix))
                            panel = (entry, dataclasses.replace(load, predecessors=("w2_entry_issue",)),
                                     deposit, setup, *consumers, scale)
                    else:
                        panel = (load, deposit, read, issue, matrix, scale)
                else:
                    unpack = PipelineStageDemand("fp8_unpack_issue", "compute:warp_issue", frac)
                    panel = (load, unpack, matrix, scale)
                new_tasks.append(dataclasses.replace(task, stages=panel))
            store = pattern.tasks[-1]
            write, = store.stages
            epilogue = ()
            if routed:
                epilogue = (
                    PipelineStageDemand("router_weight_load", "memory:routed_weight_read", 1.0 / tasks,
                        prior_resources=("compute:compute_fma",), include_first_request_latency=True,
                        burst_drains_at_path_capacity=True),
                    PipelineStageDemand("router_multiply", "compute:compute_fma", routed_fraction / tasks),
                )
            if work.w2_program:
                route_load, multiply = epilogue
                route_address = w2_issue("w2_router_address", 12, 24,
                    prior_resources=("compute:compute_fma",))
                route_load = dataclasses.replace(route_load, predecessors=("w2_router_address",))
                output_address = w2_issue("w2_output_address", 22, 38, predecessors=(),
                    start_predecessors=("router_weight_load",))
                multiply = dataclasses.replace(multiply, predecessors=("router_weight_load", "w2_output_address"))
                epilogue = (route_address, route_load, output_address, multiply)
            write = dataclasses.replace(write, predecessors=("router_multiply",) if routed else (),
                prior_resources=("compute:compute_fma",))
            if work.compiled_loop:
                epilogue += (
                    PipelineStageDemand("output_pack", "compute:warp_issue",
                        work.pack_instructions / (tasks * issue_per_cta),
                        predecessors=write.predecessors, prior_resources=("compute:compute_fma",)),
                    PipelineStageDemand("output_shared_relayout", "resource:smem",
                        work.relayout_bytes / (work.shared_per_cta * tasks)),
                )
                write = dataclasses.replace(write, predecessors=("output_shared_relayout",))
                if work.w2_program:
                    # 2590..2630 issues the shared relay and final addresses.
                    # The issue port can progress while shared memory is busy.
                    drain_issue = w2_issue("w2_store_issue", 10, 33, predecessors=("output_pack",))
                    epilogue += (drain_issue,)
                    write = dataclasses.replace(write, predecessors=("output_shared_relayout", "w2_store_issue"))
            new_tasks.append(dataclasses.replace(store, stages=(*epilogue, write)))
            patterns.append(dataclasses.replace(pattern, tasks=tuple(new_tasks)))
        programs.append(dataclasses.replace(program, patterns=tuple(patterns)))
    buffers = inp.pipeline_plan.buffers
    if work.compiled_loop:
        ring, = buffers
        buffers = (dataclasses.replace(ring, consumer_stage=(
            "before_weight_refill" if work.w1_refill else "operand_shared_read")),)
    if work.w1_refill:
        _, counts = _routing(kernel)
        _, _, depth, width = _projection(kernel)
        cold_payload = sum(count > 0 for count in counts) * depth * width
        transport_ns = cold_payload * 1e9 / service["cold_weight_bytes_per_s"]
        if "shared_expert_quantizer_in_flight" in kernel.attributes:
            # The earliest W1 warp still executes the compiled input prefix.
            # All K instructions of the last completing SM follow its entry.
            # Chipwide ingress and stores continue to compete in the full pipeline.
            loop_ns = _glm_w1_compact_loop_ns(hardware, service, residents, k_panels)
            transport_ns = max(transport_ns, 840 * 1e9 / inp.sm_freq_hz + initial_payload_ns + loop_ns)
        existing_floor = inp.execution_time_floor_ns
        inp = dataclasses.replace(inp, execution_time_floor_ns=(
            transport_ns if existing_floor is None else max(existing_floor, transport_ns)))
    loop_limitations = (
        ("compiled_loop_issue_and_shared_panel_payload_bounds",
         "averaged_prologue_writes_and_intrapanel_overlap")
        if work.compiled_loop else
        ("packed_FP8_conversion_issue_bound_and_stage_averaged_instruction_interleaving",))
    return dataclasses.replace(inp, pipeline_plan=dataclasses.replace(
        inp.pipeline_plan, tasks=tuple(programs), buffers=buffers),
        support_level="partial", limitations=(*(
            item for item in inp.limitations if item not in (
                "moe_physical_worker_assignment_unavailable",
                "moe_load_compute_store_buffer_lifecycle_unavailable")),
            f"triton_3_7_1_sm90_static_candidate_{slots}_operand_slots_FP16_m16n8k16",
            ("concurrent_shared_expert_admission_critical_SM" if "shared_expert_quantizer_in_flight" in kernel.attributes
             else "uniform_CTA_placement_and_compulsory_HBM_reuse_reference"),
            *loop_limitations,
            *(("w1_shared_fragment_and_scalar_load_completion_dependencies",) if work.w1_refill else ()),
            "deployed_binary_registers_and_cache_residency_unobserved"))


def _fp8_operand_source(kernel):
    # The live traffic, issued tiles and row count accompany this key.
    # Keep the entire remaining launch, placement and replay contract.
    attributes = {key: value for key, value in kernel.attributes.items()
                  if key not in ("tokens_per_expert", "local_tokens_per_expert")}
    return {**vars(kernel), "attributes": attributes}


def has_fp8_expert_work(kernel, hardware):
    """Explicit SM90 Triton route ABI, including aligned vLLM 0.30 expert maps."""
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe_fp8 import has_fp8_fused_moe_source

    # An explicit vLLM invocation fixes the source tile even on H20. This
    # does not qualify a device for the compiled H200 decode program.
    if SOURCE_FUSED_MOE_W2_ROUTED_WEIGHT_PROGRAM_PARAMETER not in kernel.launch.parameters:
        return False
    if kernel.launch.algorithm.startswith(_FP8_BLOCK_SOURCE_ALGORITHM_PREFIXES):
        selected = hardware.hardware_id in SM90_SOURCE_HARDWARE_IDS
    else:
        selected = (hardware.supports_source_contract("bf16_fp8_expert_source_launch_binding")
                    and has_fp8_fused_moe_source(kernel))
    if selected:
        _validate_fp8_operands(kernel, hardware)
        _fp8_block_launch_invariants(kernel)
        _source_routed_weight_program(kernel)
    return selected


def _fp8_source_work(kernel, hardware):
    """Preserve the typed FP8 operands and producer dependencies of the selected source."""
    from contextlib import nullcontext
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import fp8_fused_moe_prediction_work
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import fused_moe_source_work
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe_fp8 import has_fp8_fused_moe_source

    if not has_fp8_fused_moe_source(kernel):
        # vLLM 0.30 carries its own prepared-stage contract.
        return nullcontext()
    return fused_moe_source_work(kernel, fp8_fused_moe_prediction_work(kernel, hardware))


def _validate_fp8_operands(kernel, hardware):
    if hardware.kernel_memory_model != "gpu_mshr":
        raise NotImplementedError(
            "FP8 block FUSED_MOE is modeled only for GPU memory hierarchies")
    if kernel.dtype != "bf16":
        raise ValueError("FP8 block FUSED_MOE requires BF16 compute dtype")
    if kernel.attributes["routed_weight_dtype"] != "fp8":
        raise ValueError("FP8 block FUSED_MOE requires FP8 routed weights")
    if ("shared_expert_quantizer_in_flight" in kernel.attributes
            and (not _glm_fp8_naive_sm90_program(kernel, hardware) or kernel.shape["hidden"] != 6144
                 or kernel.launch.grid_size != 256 or kernel.variant != "w1")):
        raise ValueError("concentrated W1 admission requires the H200 SM90 M8/N32/K128 source program")


def _fp8_block_operations(kernel, tensor_work, scale_work, routed_rows, columns):
    """Charge the router multiply to the selected program's scalar resource."""
    router = _source_routed_weight_scale_operations(
        kernel, routed_rows=routed_rows, projection_n=columns)
    if kernel.launch.algorithm.startswith(_FP8_BLOCK_SOURCE_ALGORITHM_PREFIXES):
        # vLLM 0.30 scales FP32 accumulators before the BF16 store.
        scale_work += router
        router = 0.0
    return {"compute_tensor": tensor_work, "compute_fma": scale_work,
            "compute_alu": router, "compute_sfu": 0.0}


def _fp8_block_model(kernel: KernelSpec, hardware, *, issued_only=False) -> Tuple[PredictionInput, float]:
    """Price the FP8 block Triton launch with the grouped-GEMM service model.

    The template is the resident-wave K pipeline of the BF16
    ``grouped_gemm_tile_pipeline``: one fixed span, then per resident wave one
    service round per BK128 block, each round the larger of the measured
    local K-round interval of this tile program and the DRAM round service,
    plus the early-return CTA tail.  Aggregate hierarchy traffic and Tensor
    work stay independent resource bounds.  Tensor operations are expressed
    in the primary Tensor variant's units using the HWSpec FP8/primary rate
    ratio; the per-block dequantization ``acc += dot * a_scale * b_scale``
    is FMA-pipe work (one multiply and one fused multiply-add per
    accumulator element per K block).
    """

    _validate_fp8_operands(kernel, hardware)
    variant, _, projection_k, projection_n = _projection(kernel)
    tile_m, tile_n, _ = _tile(kernel)
    compiled_decode = _glm_fp8_naive_sm90_program(kernel, hardware)
    traffic, populated_m_tiles = _fp8_block_traffic(kernel)
    n_tiles = math.ceil(projection_n / tile_n)
    if issued_only or not populated_m_tiles:
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import grouped_control_traffic

        naive = _fp8_block_assignment(kernel) == "naive"
        ingress, unique = grouped_control_traffic(kernel.launch.grid_size, populated_m_tiles, n_tiles,
                                                  sorted_ids_per_tile=0 if naive else tile_m)
    if not populated_m_tiles:
        # Every CTA reads the same num_tokens_post_padded scalar and exits
        # before the matrix operands when this rank received zero routes.
        demand = build_forward_demand(ingress, unique, False, {})
        return build_aggregate_gpu_input(kernel, hardware, demand, write_l2_bytes=0, write_dram_bytes=0,
            issued_only=issued_only,
            limitations=("FP8_rank_without_local_routes_reads_post_pad_and_exits",)), unique
    if not issued_only and not compiled_decode:
        program, pipeline_row = _fp8_block_tile_pipeline(kernel, hardware)
    local_counts, _ = _fp8_block_counts(kernel)
    routed_rows = float(sum(local_counts))
    if compiled_decode and not issued_only:
        from astermind.engine.compute.uni3sim.src.kernel._service_program import bind_private_input
        from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import _bind_pipeline_checks, prepared_work_key
        from astermind.engine.compute.uni3sim.src.kernel.predictors.common import _private_work, _untimed_work
        # Re-evaluate routing, operand bytes and launch invariants above.
        # The compiled pipeline sees the histogram only through these
        # quantities, including the compulsory read of each active expert.
        slot = prepared_work_key(kernel, hardware,
            (_fp8_block_model, traffic, populated_m_tiles, routed_rows), projection=_fp8_operand_source)
        if slot is not None:
            table, key = slot
            if key in table:
                table.move_to_end(key)
                snapshot, checks = table[key]
                _bind_pipeline_checks(snapshot, checks)
                work = bind_private_input(_private_work(snapshot), hardware, snapshot, checks)
                return work, traffic.compulsory_bytes
    # K rounds of the tile program (BLOCK_SIZE_K 64 or 128); the scaled dot
    # accumulates once per round.
    k_blocks = projection_k // _tile(kernel)[2]
    if compiled_decode:
        # Eight m16n8k16 instructions per warp and four warps per CTA.
        tensor_work = float(2 * 4 * 16 * 8 * projection_k * populated_m_tiles * n_tiles)
    else:
        fp8_rate = hardware.resource_by_role("compute_tensor_fp8").capacity
        primary_rate = hardware.resource_by_role("compute_tensor").capacity
        if fp8_rate <= 0.0 or primary_rate <= 0.0:
            raise ValueError("FP8 block FUSED_MOE requires positive Tensor rates")
        tensor_work = grouped_dot_operations(
            populated_m_tiles, tile_m, tile_n, _tile(kernel)[2], projection_k, projection_n)
        tensor_work = tensor_work * primary_rate / fp8_rate
    dequantization_flops = float(
        3 * populated_m_tiles * tile_m * n_tiles * tile_n * k_blocks)
    # The compiled decode W2 covers the entire 8xBN accumulator. Store
    # predicates only trim the final BF16 writes.
    flops = _fp8_block_operations(kernel, tensor_work, dequantization_flops,
        populated_m_tiles * tile_m if compiled_decode else routed_rows,
        n_tiles * tile_n if compiled_decode else projection_n)
    demand = build_forward_demand(
        traffic.l2_total_bytes, traffic.dram_total_bytes, False, flops)
    execution_units = None
    if not issued_only and "shared_expert_quantizer_in_flight" in kernel.attributes:
        # An incompatible peer can leave only a subset of SMs available at
        # admission. Workgroups stay on their assigned SM until retirement.
        # Use the busiest SM's residency in the per-SM service calculation.
        # Neither the global payload nor the physical grid changes.
        residents = _glm_fp8_ctas_per_sm(kernel, hardware)
        execution_units = math.ceil(kernel.launch.grid_size / residents)
    eta, wave_efficiency, active_units = launch_wave_geometry(kernel, hardware, execution_units=execution_units)
    inp = PredictionInput(
        demand_per_resource=demand,
        eta=eta,
        wave_efficiency=wave_efficiency,
        active_units=active_units,
        sm_freq_hz=hardware.nominal_sm_freq_hz,
        dram_freq_hz=hardware.nominal_dram_freq_hz,
        grid_size=kernel.launch.grid_size,
        work_blocks=min(kernel.launch.grid_size, populated_m_tiles * n_tiles),
        block_size=kernel.launch.block_size,
        launch_grid=kernel.launch.grid,
        launch_block=kernel.launch.block,
        variant=variant,
        mem_model="gpu_mshr",
        compute_demands=(),
        memory_paths=(),
        pipeline_plan=None,
        launch_task_kind="generic",
        include_dispatch_overhead=True,
        dram_capacity_multiplier=1.0 if issued_only else hardware.dram_protocol_efficiency_l1cached,
        support_level="aggregate_only",
        limitations=gpu_partial_limitations(
            hardware,
            "moe_gather_service_class_not_separated",
            "moe_physical_worker_assignment_unavailable",
            "moe_l2_residency_order_unavailable",
            "moe_load_compute_store_buffer_lifecycle_unavailable",
            *(("moe_rank_distinct_W1_input_rows_lower_bound",)
              if variant == "w1" and kernel.attributes["expert_parallel_size"] > 1 else ()),
        ),
    )
    producers, requests_per_producer = gpu_memory_source(hardware)
    structured = attach_structured_contract(
        inp,
        hardware,
        transaction_bytes=None,
        path_name="global_memory",
        source_producers_per_unit=producers,
        independent_requests_per_producer=requests_per_producer,
        frontend_rate_per_unit_s=None,
    )
    structured = _split_gpu_grouped_gemm_memory_paths(structured, traffic)
    if issued_only:
        if compiled_decode:
            tasks = populated_m_tiles * n_tiles
            work = _glm_fp8_panel_work(kernel, tasks, k_blocks)
            structured = work.apply(structured, tasks, int(kernel.launch.parameters["num_warps"]))
        return _with_grouped_control_reads(structured, ingress, unique, naive=naive), traffic.compulsory_bytes + unique
    if compiled_decode:
        work = _glm_fp8_naive_operand_pipeline(structured, kernel, hardware,
            populated_m_tiles * n_tiles, k_blocks)
        if slot is not None and _untimed_work(work):
            checks = {}
            table.remember(key, (_private_work(work), checks))
            _bind_pipeline_checks(work, checks)
        return work, traffic.compulsory_bytes
    pipeline_plan = GpuGroupedGemmPipelineEnvelopeDemand(
        active_ctas=populated_m_tiles * n_tiles,
        k_tiles=k_blocks,
        resident_ctas_per_sm=pipeline_row[
            "resident_ctas_per_sm_by_variant"][variant],
        dram_read_bytes=traffic.dram_read_bytes,
        fp8_block_program=program,
    )
    structured = dataclasses.replace(
        structured,
        pipeline_plan=pipeline_plan, support_level="partial",
        limitations=(*structured.limitations, "fp8_measured_program_resident_wave_K_panel_schedule"),
        phase_ledger=_grouped_matmul_phase_ledger(structured,
            fp8_scale_accumulation_operations=(dequantization_flops
                if kernel.launch.algorithm.startswith(_FP8_BLOCK_SOURCE_ALGORITHM_PREFIXES) else None)),
    )
    return structured, traffic.compulsory_bytes


def kimi_ep_marlin_logical_work(kernel: KernelSpec):
    """Useful rank-local W4A16 matrices and unmasked SiLU.

    EP-off retains all 384 experts at the producer's actual local I. EP
    DP/SP1 keeps token rows replicated while the linear expert map masks
    each rank's assignments. Ordinary (unclamped) apply_moe_activation still
    consumes every token/top-k row, including rows no local GEMM wrote.
    The map-aware final sum skips those intermediate rows and writes zero
    when none are local. No padding, issued loads, zero-grid launch or
    initialized values for the unwritten activation inputs are invented.
    """
    if (kernel.kind is not KernelType.FUSED_MOE or kernel.variant != "routed_experts"
            or kernel.dtype != "bf16"
            or kernel.launch is not None or kernel.execution_support != "unsupported"
            or "mathematical_program" not in kernel.attributes
            or kernel.attributes["mathematical_program"] != "kimi_ep_marlin_swiglu_v1"
            or kernel.attributes["routed_weight_dtype"] != "int4"
            or kernel.attributes["weight_group_size"] != 32
            or kernel.attributes["routed_scaling_factor"] != 1.0
            or kernel.attributes["swiglu_limit"] is not None
            or (kernel.shape["experts"], kernel.shape["topk"], kernel.shape["hidden"]) != (384, 8, 7168)):
        raise ValueError("Kimi EP Marlin work requires its exact unbound BF16/INT4 source program")
    tokens, topk, hidden, width = (kernel.shape[name] for name in ("tokens", "topk", "hidden", "intermediate"))
    counts, local = _routing(kernel)
    rank = kernel.attributes["expert_rank"]
    ep = kernel.attributes["expert_parallel_size"]
    owned = linear_expert_partition(kernel.shape["experts"], ep, rank)
    if (tuple(kernel.attributes["owned_experts"]) != owned or sum(counts) != tokens * topk
            or any(count > tokens for count in counts)
            or local != tuple(count if index in owned else 0 for index, count in enumerate(counts))):
        raise ValueError("Kimi EP Marlin requires distinct per-token experts, conserved global rows and its exact linear local expert map")
    routed, active = sum(local), sum(count > 0 for count in local)
    full_rows = tokens * topk
    elements = full_rows * width
    arithmetic = silu_source_arithmetic(elements, kernel.dtype, has_clamp=False)
    stages = []

    def stage(name, payloads, *, tensor=0, scalar=0, sfu=0):
        demand = {role: 0 for role in ("compute_tensor", "compute_vector", "compute_reduction",
            "compute_fma", "compute_sfu", "compute_alu")}
        demand.update(compute_tensor=tensor, compute_fma=scalar, compute_sfu=sfu)
        record = {"stage": name, "payload_bytes": payloads,
            "logical_bytes": sum(payloads.values()), "demand": demand}
        stages.append(record)
        return record

    w13 = stage("w13", {"hidden_row_uses": 2 * routed * hidden,
        "packed_int4_weights": active * 2 * hidden * width // 2,
        "bf16_group32_scales": 2 * active * 2 * width * (hidden // 32),
        "valid_gate_up_output": 4 * routed * width}, tensor=4 * routed * hidden * width)
    activation = stage("silu_mul", {"full_gate_up_input": 4 * elements,
        "full_activated_output": 2 * elements},
        scalar=arithmetic["baseline_demand"]["compute_fma"], sfu=arithmetic["baseline_demand"]["compute_sfu"])
    activation.update(elements=elements, source_rows=full_rows, source_arithmetic=arithmetic)
    w2 = stage("weighted_w2", {"local_activated_input": 2 * routed * width,
        "packed_int4_weights": active * hidden * width // 2,
        "bf16_group32_scales": 2 * active * hidden * (width // 32),
        "fp32_router_weight_uses": 4 * routed, "local_weighted_output": 2 * routed * hidden},
        tensor=2 * routed * width * hidden, scalar=routed * hidden)
    reduction = stage("map_aware_sum", {"local_intermediate_input": 2 * routed * hidden,
        "int32_topk_id_uses": 4 * full_rows if ep > 1 else 0,
        "int32_expert_map_uses": 4 * full_rows if ep > 1 else 0,
        "bf16_output": 2 * tokens * hidden}, scalar=routed * hidden)
    return {"global_routed_rows": full_rows, "local_routed_rows": routed, "active_local_experts": active,
        "matrix_stages": (w13, w2), "activation": activation, "weighted_sum": reduction,
        "source_stage_order": tuple(part["stage"] for part in stages), "stages": tuple(stages),
        "logical_bytes": sum(part["logical_bytes"] for part in stages),
        "actual_provider_bound": False, "complete_source_service": False, "normal_capacity_accepted": False,
        "limitations": ("useful_unpadded_local_matrix_math_not_issued_MMA_or_actual_launch",
            "full_unmasked_activation_includes_unwritten_nonlocal_rows_without_asserting_their_values",
            "INT4_dequantization_scale_conversion_padding_alignment_scan_and_integer_services_unpriced",
            "IDs_and_map_bytes_are_logical_role_uses_not_per_vector_pack_issued_loads_or_DRAM",
            "map_aware_sum_counts_source_acc_zero_plus_each_valid_value_not_unknown_per_token_minimal_adds",
            "callee_workspace_compiler_lifetimes_rounded_arithmetic_and_runtime_unbound")}


def unquantized_bf16_experts_logical_work(kernel: KernelSpec):
    """Useful BF16 expert stages; routing is an already supplied producer.

    Reuse the ordinary typed matmul and SiLU work. Weights are read once per
    active expert, never replaced by one shared dense matrix. This is not a
    claim about native padding, backend choice or deployed launch geometry.
    """
    if (kernel.kind is not KernelType.FUSED_MOE or kernel.variant != "routed_experts"
            or kernel.dtype != "bf16" or kernel.attributes["mathematical_program"] not in BF16_EXPERT_MATH_CONTRACTS
            or ("source_projection_scope" not in kernel.attributes and not HWSpec.source_contract_supported(
                BF16_EXPERT_MATH_CONTRACTS[kernel.attributes["mathematical_program"]], kernel.hardware_id))
            or kernel.launch is not None or kernel.execution_support != "unsupported"):
        raise ValueError("BF16 experts require an unbound source or explicit rank-local specification projection")
    tokens, topk, hidden, width = (kernel.shape[name] for name in ("tokens", "topk", "hidden", "intermediate"))
    counts, local = _routing(kernel)
    from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import fused_moe_routed_tokens
    routed_tokens = fused_moe_routed_tokens(kernel)
    ep_size, rank = (kernel.attributes[name] for name in ("expert_parallel_size", "expert_rank"))
    owned = linear_expert_partition(kernel.shape["experts"], ep_size, rank)
    if (tuple(kernel.attributes["owned_experts"]) != owned
            or local != tuple(count if index in owned else 0 for index, count in enumerate(counts))
            or sum(counts) != routed_tokens * topk):
        raise ValueError("BF16 experts require conserved assignments and exact linear ownership")
    mapped = ep_size > 1
    full_rows, routed, valid_rows = tokens * topk, sum(local), sum(counts)
    legacy = kernel.attributes["mathematical_program"] == "unquantized_bf16_legacy_grouped_swiglu_v1"
    modular = "bf16_expert_model" in kernel.attributes
    separate_zero = mapped and not legacy and not modular
    matrices = []
    for stage, k, n in (("w13", hidden, 2 * width), ("w2", width, hidden)):
        work = tuple(_unquantized_matmul_math({"b": 1, "m": count, "n": n, "k": k},
            "bf16", 2, stage) for count in local if count)
        operands = tuple(operand for part in work for operand in part["operands"])
        if (legacy or modular) and valid_rows > routed:
            # A nonlocal expert block writes zeros for its valid rows before
            # returning without reading either matrix operand.
            elements = (valid_rows - routed) * n
            operands += ({"role": stage + "_nonlocal_zero", "dtype": "bf16", "elements": elements,
                "bytes": 2 * elements, "access": "write"},)
        matrices.append({"stage": stage,
            "mathematical_tensor_flops": sum(part["mathematical_tensor_flops"] for part in work),
            "operands": operands, "logical_bytes": sum(operand["bytes"] for operand in operands)})
    return {"routed_rows": routed, "active_experts": sum(count > 0 for count in local),
        "matrix_stages": matrices, "quantization_inputs": (),
        **_expert_swiglu_reduction_work(tokens, topk, hidden, width, routed, full_rows if mapped else routed, "bf16"),
        "global_routed_rows": valid_rows,
        "output_initialization_bytes": 2 * full_rows * hidden if separate_zero else 0,
        "source_stage_order": ("w13", "silu_mul", *(("zero_output",) if separate_zero else ()), "w2", "weighted_sum"),
        "actual_provider_bound": False, "complete_source_service": False}


def _expert_swiglu_reduction_work(tokens, topk, hidden, width, routed, vector_rows, dtype):
    """Shared mathematical activation and FP32-route weighted output work."""
    elements = vector_rows * width
    return {"activation": {"elements": elements, "logical_bytes": 6 * elements,
            "source_arithmetic": silu_source_arithmetic(elements, dtype, has_clamp=False),
            "exp_operations": elements, "reciprocal_operations": 0},
        "weighted_sum": {"multiply_flops": routed * hidden,
            "addition_flops": tokens * (topk - 1) * hidden,
            "logical_bytes": 2 * vector_rows * hidden + 4 * routed + 2 * tokens * hidden},
        "routing_id_payload_read_bytes": 4 * tokens * topk,
        "global_routed_rows": tokens * topk, "vector_rows": vector_rows}


_QUANTIZER_ADMISSION = HWSpec.source_contract_supported, HWSpec.source_contract_supported.__code__


def _expert_quantization_spec(kernel, rows, columns):
    """Share a checked quantizer declaration only within this physical plan."""
    hardware_id = kernel.hardware_id
    refined = "fp8_block_size" in kernel.attributes
    group = kernel.attributes["fp8_block_size"] if refined else 128
    program = REFINED_FP8_MOE_QUANT if refined else "vllm_0_30_group_fp8_fp32_scales"
    current = _current_plan_storage()
    if (current is not None and type(kernel) is KernelSpec and type(hardware_id) is str
            and type(rows) is int and type(columns) is int and type(group) is int
            and HWSpec.source_contract_supported is _QUANTIZER_ADMISSION[0]
            and HWSpec.source_contract_supported.__code__ is _QUANTIZER_ADMISSION[1]):
        key = _expert_quantization_spec, hardware_id, rows, columns, group, program
        if key in current:
            spec, records = current[key]
            # Keep the hardware admission check live. A retained child may
            # have had its nested attributes replaced since its last use.
            if _config_matcher()(records):
                if not HWSpec.source_contract_supported("conditional_fp8_group_quant_source_math", hardware_id):
                    raise ValueError("conditional FP8 quantizer requires its unbound source program")
                return spec
            del current[key]
    else:
        current = None
    spec = KernelSpec(kind=KernelType.VECTOR, hardware_id=hardware_id,
        shape={"element_count": rows * columns, "rows": rows, "columns": columns}, dtype="bf16",
        variant="fp8_group_quant", attributes={"group_size": group, "source_program": program},
        launch=None, execution_support="unsupported", unsupported_reason="launch_selector_unavailable")
    if current is not None:
        try:
            records = _kernel_records(spec)
        except PermissionError:
            # A restricted host may prohibit inspecting a proxy's owner.
            return spec
        if records is not None:
            current[key] = spec, records
    return spec


def block_fp8_experts_logical_work(kernel: KernelSpec):
    """Declared useful W13 -> SwiGLU -> W2 -> weighted sum program.

    EP filters nonlocal assignment blocks. Activation and its quantizer
    process every slot; the whole W2 output is zeroed before local writes.
    Unwritten W1 activation values are not asserted to be initialized.
    Per-expert matmul operands are logical role uses, not measured DRAM or
    provider padding/metadata. Quantization reuses the independent source
    program; routing logits/selection remain a separate required producer.
    """
    if (kernel.kind is not KernelType.FUSED_MOE or kernel.variant != "routed_experts"
            or "mathematical_program" not in kernel.attributes
            or kernel.attributes["mathematical_program"] not in ("block_fp8_swiglu_v1", "block_fp8_replicated_ep_swiglu_v1")
            or kernel.launch is not None or kernel.execution_support != "unsupported"):
        raise ValueError("FP8 expert logical work requires its unbound mathematical program")
    tokens, topk, hidden, width = (kernel.shape[name] for name in ("tokens", "topk", "hidden", "intermediate"))
    counts, local = _routing(kernel)
    replicated_ep = kernel.attributes["mathematical_program"] == "block_fp8_replicated_ep_swiglu_v1"
    if not replicated_ep and (counts != local or tuple(kernel.attributes["owned_experts"]) != tuple(range(kernel.shape["experts"]))):
        raise ValueError("FP8 mathematical experts must preserve the complete expert axis")
    routed = sum(local)
    full_rows = tokens * topk
    if sum(counts) != full_rows or (not replicated_ep and routed != full_rows):
        raise ValueError("FP8 mathematical experts must conserve token/top-k assignments")
    if replicated_ep:
        rank = kernel.attributes["expert_rank"]
        owned = linear_expert_partition(kernel.shape["experts"], kernel.attributes["expert_parallel_size"], rank)
        # Linear placement is one contiguous slice, including empty ranks.
        start = owned[0] if owned else 0
        stop = start + len(owned)
        if (tuple(kernel.attributes["owned_experts"]) != owned or any(count > tokens for count in counts)
                or local != (0,) * start + counts[start:stop] + (0,) * (len(counts) - stop)):
            raise ValueError("replicated FP8 EP requires conserved distinct assignments and exact linear local experts")
    matrices = []
    block = kernel.attributes["fp8_block_size"] if "fp8_block_size" in kernel.attributes else 128
    native = (type(hidden) is int and type(width) is int and type(block) is int
              and all(type(count) is int and count >= 0 for count in local))
    active = len(local) - local.count(0) if native else None
    for stage, k, n in (("w13", hidden, 2 * width), ("w2", width, hidden)):
        payload = {}
        if native and active:
            # Each activation and output term is linear in its row count.
            # Only the weights and their scales are per nonempty matrix.
            operands, scales = _block_fp8_matmul_payloads(1, routed, n, k, group_size=block)
            operands["weight_payload"] *= active
            scales["weight_scales"] *= active
            payload = {**operands, **scales}
        elif not native:
            for count in local:
                if count:
                    operands, scales = _block_fp8_matmul_payloads(1, count, n, k, group_size=block)
                    for name, value in {**operands, **scales}.items():
                        if name not in payload:
                            payload[name] = 0
                        payload[name] += value
        matrices.append({"stage": stage, "mathematical_fp8_flops": 2 * routed * k * n,
            "payload_bytes": payload, "logical_bytes": sum(payload.values())})
    vector_rows = full_rows if replicated_ep else routed
    # In a modular dispatch the quantizer has its own KernelSpec and
    # runs on local rows before the collective. Only W2 needs local quantization.
    prequantized = "source_input_quantization" in kernel.attributes
    quantization_inputs = ((vector_rows, width),) if prequantized else ((tokens, hidden), (vector_rows, width))
    return {"routed_rows": routed,
        "active_experts": active if native else sum(count > 0 for count in local),
        "matrix_stages": matrices,
        "quantization_inputs": quantization_inputs,
        **_expert_swiglu_reduction_work(tokens, topk, hidden, width, routed, vector_rows, kernel.dtype),
        "output_initialization_bytes": 2 * full_rows * hidden if replicated_ep else 0,
        "source_stage_order": (*(() if prequantized else ("quantize_input",)), "w13", "silu_mul", "quantize_activated",
            *(("zero_output",) if replicated_ep else ()), "w2", "weighted_sum"),
        "actual_provider_bound": False, "complete_source_service": False,
        "limitations": ("useful_unpadded_mathematical_tensor_program_only",
            "per_expert_operand_role_payload_not_observed_DRAM_or_cache_traffic",
            "scale_application_cast_comparison_address_and_alignment_services_unpriced",
            "internal_allocation_workspace_padding_compiler_and_backend_unbound",
            "routing_probability_scale_already_in_weights_no_duplicate_output_scale")}


def sglang0519_fp8_fused_shared_logical_work(kernel: KernelSpec):
    """Declared0.5.19 CUTLASS useful math and role payloads, without launch.

    Preserve the external256-expert histogram. The final routed column is
    one shared expert with every token, constructed only inside this callee
    work account. Quantization follows this caller's own unrounded CUDA JIT
    source, not a vLLM quantizer identity or a different SGLang recipe.
    """
    if (kernel.kind is not KernelType.FUSED_MOE or kernel.variant != "routed_experts"
            or not HWSpec.source_contract_supported("sglang_0_5_19_symbolic_fused_shared_moe", kernel.hardware_id)
            or kernel.dtype != "bf16" or kernel.launch is not None or kernel.execution_support != "unsupported"
            or kernel.attributes["mathematical_program"] != "sglang_0_5_19_fp8_fused_shared_swiglu_v1"
            or (kernel.shape["experts"], kernel.shape["topk"], kernel.shape["hidden"], kernel.shape["intermediate"]) != (256, 8, 7168, 256)
            or kernel.attributes["expert_parallel_size"] != 1 or kernel.attributes["expert_rank"] != 0
            or kernel.attributes["routed_weight_dtype"] != "fp8" or kernel.attributes["weight_group_size"] != 0
            or kernel.attributes["fused_shared_experts"] != 1 or kernel.attributes["routed_scaling_factor"] != 1.0
            or kernel.attributes["swiglu_limit"] is not None):
        raise ValueError("SGLang0.5.19 experts require their exact no-launch fused-shared source program")
    tokens, hidden, width = (kernel.shape[name] for name in ("tokens", "hidden", "intermediate"))
    counts, local = _routing(kernel)
    if (counts != local or tuple(kernel.attributes["owned_experts"]) != tuple(range(256))
            or sum(counts) != tokens * 8 or any(count > tokens for count in counts)):
        raise ValueError("SGLang routed histogram must retain256 conserved distinct-expert assignments")
    expert_rows = (*counts, tokens)
    routes = tokens * 9
    stages = []

    def stage(name, payload, *, fp8_flops=0, scalar=0, sfu=0):
        demand = {role: 0 for role in ("compute_tensor", "compute_vector", "compute_reduction",
            "compute_fma", "compute_sfu", "compute_alu")}
        demand.update(compute_fma=scalar, compute_sfu=sfu)
        value = {"stage": name, "payload_bytes": payload, "logical_bytes": sum(payload.values()),
            "mathematical_fp8_flops": fp8_flops, "demand": demand}
        stages.append(value)
        return value

    def quantize(name, rows, columns):
        elements = rows * columns
        groups = elements // 128
        # CUDA JIT source: raw_scale=amax*(1/448), quant_scale=448/amax,
        # followed by one value multiply. Abs/max/cast/clamp stay unpriced.
        value = stage(name, {"bf16_input": 2 * elements, "fp8_output": elements,
            "fp32_scale_output": 4 * groups}, scalar=elements + 2 * groups)
        value.update(elements=elements, groups=groups, source_group_size=128,
            source_scale_ue8m0=False, source_column_major=False, source_fuse_silu=False,
            source_masked_m=None)
        return value

    stage("prepare_route_maps", {"int32_topk_ids": 4 * routes,
        "int32_input_map": 4 * routes, "int32_output_map": 4 * routes})
    quantize("quantize_input", tokens, hidden)
    shuffle = stage("shuffle_input_and_scales", {"fp8_input_row_uses": routes * hidden,
        "fp8_shuffled_output": routes * hidden, "fp32_scale_row_uses": 4 * routes * (hidden // 128),
        "fp32_shuffled_scales": 4 * routes * (hidden // 128), "int32_input_map": 4 * routes})
    shuffle["source_requested_map_bytes"] = 4 * routes * -(-hidden // 4096)
    for name, reduction, columns in (("w13", hidden, 2 * width), ("w2", width, hidden)):
        payload = {}
        for count in expert_rows:
            if count:
                operands, scales = _block_fp8_matmul_payloads(1, count, columns, reduction)
                for role, amount in {**operands, **scales}.items():
                    if role not in payload:
                        payload[role] = 0
                    payload[role] += amount
        stage(name, payload, fp8_flops=2 * routes * reduction * columns)
        if name == "w13":
            elements = routes * width
            common = silu_source_arithmetic(elements, kernel.dtype, has_clamp=False)
            # This JIT source has no runtime alpha/beta multiply/add. Reuse
            # the common primitives, removing those two absent operations.
            arithmetic = {**common,
                "mathematical_primitives": {**common["mathematical_primitives"],
                    "fp32_multiply": elements, "fp32_add": elements},
                "baseline_demand": {**common["baseline_demand"],
                    "compute_fma": common["baseline_demand"]["compute_fma"] - 2 * elements},
                "source_expression": "(gate / (1 + exp(-gate))) * up"}
            activation = stage("silu_mul", {"gate_up_input": 4 * elements,
                "activated_output": 2 * elements}, scalar=arithmetic["baseline_demand"]["compute_fma"],
                sfu=arithmetic["baseline_demand"]["compute_sfu"])
            activation.update(elements=elements, source_arithmetic=arithmetic)
            quantize("quantize_activated", routes, width)
    stage("router_weight_cast", {"fp32_weights": 4 * routes, "bf16_weights": 2 * routes})
    stage("shuffle_weighted_sum", {"bf16_expert_output": 2 * routes * hidden,
        "bf16_router_weights": 2 * routes, "bf16_result": 2 * tokens * hidden,
        "int32_output_map": 4 * routes}, scalar=2 * routes * hidden)
    return {"routed_histogram": counts, "routed_rows": tokens * 8, "shared_rows": tokens,
        "expert_rows": expert_rows, "effective_topk": 9, "all_expert_rows": routes,
        "source_stage_order": tuple(item["stage"] for item in stages), "stages": tuple(stages),
        "logical_bytes": sum(item["logical_bytes"] for item in stages),
        "actual_provider_bound": False, "complete_source_service": False,
        "limitations": ("exact_declared_sglang0519_cutlass_caller_math_not_actual_provider",
            "useful_unpadded_FP8_matrix_work_not_issued_MMA_or_runtime_allocation",
            "per_expert_role_payload_not_observed_DRAM_or_cache_traffic",
            "quant_abs_max_shuffle_conversion_clamp_address_and_PDL_services_unpriced",
            "logical_map_role_footprints_not_replayed_lane_loads_or_observed_DRAM",
            "integer_offsets_problem_descriptors_scratch_compiler_and_native_launch_unbound",
            "weight_scale_application_and_finite_precision_services_unpriced",
            "FP32_router_weights_materialize_BF16_before_weighted_sum_not_a_second_output_scale")}


def kimi_k3_marlin_expert_logical_work(kernel: KernelSpec):
    """Standard-format W4A16 Marlin source roles with K3's exact SiTU.

    This is a conditional source program on supplied routing, not an auto
    backend selection or a GPU launch. Counts are live mathematical work;
    alignment, padded MMA, conversion, scratch and reduction implementation
    remain unbound. Repeated latent-role reads are not observed DRAM.
    """
    if (kernel.kind is not KernelType.FUSED_MOE or kernel.variant != "kimi_k3_marlin_experts"
            or kernel.execution_support != "unsupported" or kernel.launch is not None):
        raise ValueError("K3 Marlin expert work requires an unbound source KernelSpec")
    tokens, experts, topk, hidden, intermediate = (kernel.shape[key] for key in (
        "tokens", "experts", "topk", "hidden", "intermediate"))
    routed = sum(kernel.attributes["local_tokens_per_expert"])
    active = sum(count > 0 for count in kernel.attributes["local_tokens_per_expert"])
    operands = []

    def operand(role, dtype, count, access):
        size = (count // 2 if dtype == "e2m1_packed" else
                {"bf16": 2, "fp32": 4, "int32": 4, "ue8m0": 1}[dtype] * count)
        operands.append({"role": role, "dtype": dtype, "elements": count,
                         "bytes": size, "access": access})

    operand("latent_per_route", "bf16", routed * hidden, "read")
    operand("topk_ids", "int32", routed, "read")
    operand("topk_weights", "fp32", routed, "read")
    operand("w13_active_weights", "e2m1_packed", active * 2 * hidden * intermediate, "read")
    operand("w13_active_scales", "ue8m0", active * 2 * intermediate * (hidden // 32), "read")
    operand("w13_output", "bf16", routed * 2 * intermediate, "write")
    operand("situ_input", "bf16", routed * 2 * intermediate, "read")
    operand("situ_output", "bf16", routed * intermediate, "write")
    operand("w2_input", "bf16", routed * intermediate, "read")
    operand("w2_active_weights", "e2m1_packed", active * hidden * intermediate, "read")
    operand("w2_active_scales", "ue8m0", active * hidden * (intermediate // 32), "read")
    operand("weighted_w2_output", "bf16", routed * hidden, "write")
    operand("combine_input", "bf16", routed * hidden, "read")
    operand("combined_latent", "bf16", tokens * hidden, "write")
    return {
        "source": "vllm/model_executor/layers/fused_moe/experts/marlin_moe.py:_fused_marlin_moe/fused_marlin_moe",
        "activation_source": "vllm/model_executor/layers/fused_moe/activation.py:apply_moe_activation:MoEActivation.SITU",
        "source_stages": ("route_alignment", "w13", "situ_and_mul", "weighted_w2", "topk_sum"),
        "experts": experts, "routed_rows": routed, "active_experts": active,
        "weight_format": {"values": "e2m1_packed", "scale": "ue8m0", "group_size": 32},
        "activation": {"name": "situ", "beta": kernel.attributes["activation_beta"],
                       "linear_beta": kernel.attributes["activation_linear_beta"],
                       "arithmetic_dtype": "fp32", "input_output_dtype": "bf16",
                       "tanhf_calls": 3 * routed * intermediate,
                       "multiplications_with_precomputed_coefficients": 7 * routed * intermediate,
                       "additions": routed * intermediate},
        "tensor_flops_live": 6 * routed * hidden * intermediate,
        "router_output_weight_multiplications": routed * hidden,
        "topk_sum_additions": tokens * hidden * (topk - 1) if kernel.attributes["expert_parallel_size"] == 1 else None,
        "apply_router_weight_on_input": False,
        "operands": tuple(operands),
        "workspace_aliases": (("w13_output", "weighted_w2_output"),),
        "alias_lifetimes": "w13 is dead after SiTU; its backing cache13 storage is reused for W2 output",
        "temporary_alignment_workspace_bound": False,
        "source_launch": None, "demand": None, "seconds": None,
        "limitations": (
            "declared_TP1_Marlin_standard_BF16_W4A16_candidate_not_actual_backend_dispatch"
            if "source_projection_scope" not in kernel.attributes and kernel.attributes["expert_parallel_size"] == 1 else
            "declared_rank_local_Marlin_standard_BF16_W4A16_mathematical_work",
            "histogram_is_supplied_provenance_not_inferred_checkpoint_logits_or_observed_topk",
            "selected_IDs_FP32_weights_are_external_inputs_selection_not_in_this_aggregate",
            "live_tensor_math_excludes_padded_MMA_and_weight_dequantization_issue_services",
            "active_weight_storage_once_not_physical_reloads_cache_or_DRAM",
            "alignment_sorted_IDs_expert_IDs_post_padded_count_and_Marlin_scratch_unbound",
            "SiTU_three_tanhf_calls_not_one_instruction_per_tanh_or_SiLU",
            "FP32_accumulation_and_BF16_W2_weighted_store_rounding_retained_not_numerical_equivalence_proof",
            "several_physical_kernels_source_aggregate_not_one_fused_GPU_launch"),
    }


def kimi_k3_marlin_expert_roofline_work(kernel: KernelSpec):
    source = kimi_k3_marlin_expert_logical_work(kernel)
    routed, active = source["routed_rows"], source["active_experts"]
    tokens, topk = kernel.shape["tokens"], kernel.shape["topk"]
    hidden, intermediate = kernel.shape["hidden"], kernel.shape["intermediate"]
    operands = {operand["role"]: operand for operand in source["operands"]}

    def demand(tensor=0, fma=0, sfu=0):
        return {"compute_tensor": float(tensor), "compute_vector": 0.0,
                "compute_reduction": 0.0, "compute_fma": float(fma),
                "compute_sfu": float(sfu), "compute_alu": 0.0}

    def stage(name, roles, stage_demand):
        return {"stage": name, "demand": stage_demand,
                "logical_bytes": sum(operands[role]["bytes"] for role in roles)}

    activation_values = routed * intermediate
    stages = (
        stage("route_alignment", ("topk_ids",), demand()),
        stage("w13", ("latent_per_route", "w13_active_weights", "w13_active_scales", "w13_output"),
              demand(tensor=4 * routed * hidden * intermediate,
                     fma=4 * active * hidden * intermediate)),
        stage("situ_and_mul", ("situ_input", "situ_output"),
              demand(fma=8 * activation_values, sfu=3 * activation_values)),
        stage("weighted_w2", ("w2_input", "w2_active_weights", "w2_active_scales",
                              "topk_weights", "weighted_w2_output"),
              demand(tensor=2 * routed * hidden * intermediate,
                     fma=2 * active * hidden * intermediate + routed * hidden)),
        stage("topk_sum", ("combine_input", "combined_latent"),
              demand(fma=routed * hidden)),
    )
    return {"stages": stages, "logical_bytes": sum(item["logical_bytes"] for item in stages),
            "source": source["source"], "source_stages": source["source_stages"],
            "tensor_flops_live": source["tensor_flops_live"],
            "dequantization_math": "two_BF16_multiplies_per_active_weight_value_once",
            "topk_source_additions": routed * hidden,
            "topk_minimal_additions": (tokens * hidden * (topk - 1)
                if kernel.attributes["expert_parallel_size"] == 1 else None),
            "price_composition": "sum_serial_stage_rooflines",
            "limitations": source["limitations"] + (
                "active_weight_dequantization_math_excludes_M_padding_reloads_and_native_issue_services",
                "public_role_bytes_and_live_math_are_an_analytical_lower_bound_not_native_latency_acceptance")}


def mxfp4_expert_boundary_work(kernel):
    """H200 EP-off W4A16 boundary: useful live work and unique caller payload."""
    if (kernel.kind is not KernelType.FUSED_MOE
            or not HWSpec.source_contract_supported("marlin_routed_expert_source_launch_binding", kernel.hardware_id)
            or kernel.variant not in ("routed_experts", "kimi_k3_marlin_experts")
            or kernel.variant == "routed_experts" and kernel.launch is None):
        raise ValueError("MXFP4 boundary work requires an H200 DSV or K3 Marlin expert contract")
    topk, hidden, storage_width = (kernel.shape[name] for name in
        ("topk", "hidden", "intermediate"))
    tokens, valid_tokens = _dsv4_masked_token_domain(kernel)
    routes = valid_tokens * topk
    physical_routes = tokens * topk
    counts = kernel.attributes["local_tokens_per_expert"]
    active = sum(count > 0 for count in counts)
    if sum(counts) != routes:
        raise ValueError("EP-off expert boundary must account for every token/route")
    if kernel.variant == "kimi_k3_marlin_experts":
        source = kimi_k3_marlin_expert_logical_work(kernel)
        a = source["activation"]
        width = storage_width
        scalar = a["multiplications_with_precomputed_coefficients"] + a["additions"]
        special = a["tanhf_calls"]
    else:
        source = dsv4_marlin_moe_source_work(kernel)
        width = source["geometry"]["logical_intermediate"]
        arithmetic = clamped_silu_source_arithmetic(routes * width, kernel.dtype)["baseline_demand"]
        scalar, special = arithmetic["compute_fma"], arithmetic["compute_sfu"]
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_marlin import marlin_alignment_geometry
        block_m, _ = marlin_alignment_geometry(tokens, topk, kernel.shape["experts"], kernel.shape["experts"])
        padded_rows = sum(-(-count // block_m) * block_m for count in counts)
        if kernel.launch.parameters["padded_rows"] != padded_rows:
            raise ValueError("Marlin metadata padded rows disagree with the declared routing histogram")
    # Three checkpoint matrices W1, W3, W2. Source-added padding columns
    # and expanded tensors do not increase the minimum payload to implement
    # the original projection. Each active expert's group32 scale is one byte.
    weights = 3 * active * hidden * width
    reads = {"hidden_bf16": 2 * tokens * hidden, "route_ids_int32": 4 * physical_routes,
        "route_weights_fp32": 4 * physical_routes,
        "active_expert_e2m1_packed": weights // 2, "active_expert_e8m0_group32_scales": weights // 32}
    # Scalar activation work is FP32. The accumulator needs (topk - 1)
    # additions. The distinct BF16 router-weight multiply, weight decoding
    # and conversion have no independently bound general packed service here.
    demand = {"compute_tensor": 6 * routes * hidden * width, "compute_vector": 0,
        "compute_fma": scalar + valid_tokens * (topk - 1) * hidden, "compute_sfu": special,
        "compute_alu": 0, "compute_reduction": 0}
    return {"demand": demand, "input_bytes": reads, "output_bytes": 2 * tokens * hidden,
        "physical_tokens": tokens, "valid_tokens": valid_tokens,
        "active_experts": active, "logical_intermediate": width, "storage_intermediate": storage_width,
        "unmapped_bf16_router_weight_multiplications": routes * hidden,
        "scope": "H200 useful W4A16 expert work, unique inputs and output at the operator boundary"}


def _mxfp4_expert_boundary_roofline(kernel, hardware):
    work = mxfp4_expert_boundary_work(kernel)
    return gpu_cache_scope_roofline(kernel, hardware, work["demand"], sum(work["input_bytes"].values()), work["output_bytes"])


def _marlin_physical_tokens(kernel):
    physical_tokens = kernel.shape["tokens"]
    if "model_input_shape" in kernel.attributes:
        physical = kernel.attributes["model_input_shape"]
        if (physical["tokens"] < kernel.shape["tokens"] or physical["topk"] != kernel.shape["topk"]
                or kernel.attributes["graph_logical_tokens"] != kernel.shape["tokens"]
                or kernel.attributes["graph_model_input_tokens"] != physical["tokens"]
                or kernel.attributes["graph_runtime_mode"] not in ("NONE", "FULL", "PIECEWISE")):
            raise ValueError("Marlin graph token domain disagrees with its physical launch inputs")
        physical_tokens = physical["tokens"]
    return physical_tokens


def _marlin_mapped_auxiliary(kernel, hardware, name, launch, method):
    """Rank-filtered SM90 kernels with known total work and unknown per-CTA routing."""
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_marlin import marlin_alignment_geometry

    counts = kernel.attributes["tokens_per_expert"]
    owned = kernel.attributes["owned_experts"]
    physical_tokens = _marlin_physical_tokens(kernel)
    block_m, capacity = marlin_alignment_geometry(physical_tokens, kernel.shape["topk"],
        kernel.shape["experts"], len(owned))
    physical_rows = physical_tokens * kernel.shape["topk"]
    if name == "activation":
        # vLLM 0.30 utils.py::_swiglu_limit_pad_aware_kernel loops over
        # all physical slots in grid.x strides. Each column tile reads the
        # ID and, for nonnegative IDs, its expert map entry. Only local
        # slots load gate/up and store the product, including the tail tile.
        width = kernel.shape["intermediate"]
        partitions = -(-width // 1024)
        if (launch.algorithm != "vllm_0_30_sm90_swiglu_limit_pad_aware"
                or launch.grid != (min(physical_rows, 256), partitions, 1)
                or launch.block != (128, 1, 1) or kernel.attributes["swiglu_limit"] is None):
            raise ValueError("mapped clamped Marlin requires the persistent SwiGLU source grid")
        clamped = kernel.attributes["swiglu_limit"] > 0
        if (launch.parameters["source_has_expert_map"] != 1
                or launch.parameters["source_has_limit"] != clamped):
            raise ValueError("mapped Marlin activation disagrees with the selected expert map or clamp")
        live = sum(counts[i] for i in owned)
        elements = live * width
        visits = partitions * (physical_rows + sum(counts))
        # Peak service counts one sector per scalar broadcast. The
        # detailed path continues to use its own transaction accounting.
        issue_bytes = hardware.l2_transaction_bytes if method == "impl_aware_roofline" else 4
        reads = 4 * elements + issue_bytes * visits
        unique_reads = 4 * (elements + physical_rows + sum(count > 0 for count in counts))
        writes = unique_writes = 2 * elements
        # The Triton source spells out gate / (1 + exp(-gate)) * up,
        # without the CUDA wrapper's alpha/beta. Count the three clamp
        # comparisons separately from the FP32 add, divide and multiply.
        checks = (physical_rows + sum(counts)) if method == "operator_roofline" else visits
        ops = {"compute_fma": 3 * elements, "compute_sfu": elements,
            "compute_alu": checks + (3 * elements if clamped else 0)}
        shared = 0
    elif name == "moe_sum":
        rows, hidden = physical_rows, kernel.shape["hidden"]
        routed = sum(counts[i] for i in owned)
        # Every vec8 lane checks the top-k ID and expert map. Only a
        # locally owned route loads an intermediate row and accumulates it.
        metadata = 4 * (rows + sum(count > 0 for count in counts))
        data = 2 * routed * hidden
        vectors = hidden // 8
        # Each full warp visits one route ID and one map slot. Broadcast
        # identical addresses within a warp, using a sector per lookup.
        reads = data + 2 * hardware.l2_transaction_bytes * rows * (-(-vectors // 32))
        unique_reads = data + metadata
        writes = unique_writes = 2 * physical_tokens * hidden
        ops = {"compute_fma": routed * hidden, "compute_alu": rows * (hidden // 8)}
        shared = 0
    else:
        from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import mapped_expert_alignment_work
        reads, writes, unique_reads, unique_writes, alu, shared = mapped_expert_alignment_work(
            name, launch, counts, owned, block_m, capacity, physical_rows=physical_rows)
        ops = {"compute_alu": alu}
    if method == "impl_aware_roofline":
        from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import stage_peak
        dram = gpu_cache_scope_dram_bytes(kernel, hardware, unique_reads, unique_writes,
            produced_read_bytes=unique_reads if name in ("moe_sum", "moe_count_and_sort", "activation") else 0,
            intermediate_write_bytes=0 if name == "moe_sum" else unique_writes)
        # One of the two alignment CTAs only initializes the sorted IDs.
        local = {**ops, "smem": shared} if name == "moe_align" else None
        if name == "activation":
            # A persistent program visits pid, pid + stride, ... . At
            # least one full-width program must process this many values.
            stride = launch.grid[0]
            busiest = -(-live // stride) * min(width, 1024)
            local = {"compute_alu": max(-(-ops["compute_alu"] // launch.grid_size),
                                        3 * busiest if clamped else 0)}
            if busiest:
                local.update(compute_fma=3 * busiest, compute_sfu=busiest)
        return stage_peak(hardware, {**ops, "l2_read": reads, "l2_write": writes, "dram": dram, "smem": shared},
            blocks=launch.grid_size, block_max=local,
            limitations=("mapped_expert_lane_order_and_atomic_contention_unknown",))
    demand = build_forward_demand(reads + writes, unique_reads + unique_writes, True, ops)
    demand["smem"] = shared
    if method == "operator_roofline":
        initial = gpu_cache_scope_roofline(kernel, hardware, demand, unique_reads, unique_writes,
            produced_read_bytes=unique_reads if name in ("moe_sum", "moe_count_and_sort", "activation") else 0,
            intermediate_write_bytes=0 if name == "moe_sum" else unique_writes)
        # The identical tag/map lookup broadcasts across lanes in moe_sum.
        # Only distinct metadata and intermediate payload is compulsory at L2.
        ports = dict(initial.t_per_resource)
        if shared:
            ports["smem"] = shared / hardware.roofline_sm_resource_peak_per_s("smem", min(launch.grid_size, hardware.num_compute_units))
        limiting = max(ports, key=ports.__getitem__)
        return dataclasses.replace(initial, t_total_s=ports[limiting], t_per_resource=ports, bottleneck_group=limiting)
    inp = build_aggregate_gpu_input(kernel, hardware, demand, launch=launch,
        write_l2_bytes=writes, write_dram_bytes=unique_writes,
        limitations=("rank_filtered_marlin_vector_payloads_without_lane_order_or_atomic_serialization",))
    return PerformanceFormula(hardware).predict_kernel(_with_graph_regime(inp, kernel))


def _marlin_auxiliary_prediction(kernel, hardware, name, launch, method):
    """Source CUDA count/scan/fill, returned rank, activation and reduction."""
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelCost, graph_replayed_launch
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_marlin import marlin_alignment_geometry
    from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import sm90_cyclic_cta_program_time

    tokens, topk, experts, hidden, intermediate = (kernel.shape[field] for field in
        ("tokens", "topk", "experts", "hidden", "intermediate"))
    rows = tokens * topk
    counts = kernel.attributes["local_tokens_per_expert"]
    mapped = kernel.attributes["expert_parallel_size"] > 1
    if mapped and (name in ("moe_align", "moe_count_and_sort", "moe_align_small_batch", "moe_sum")
            or name == "activation" and launch.algorithm == "vllm_0_30_sm90_swiglu_limit_pad_aware"):
        return _marlin_mapped_auxiliary(kernel, hardware, name, launch, method)
    local_experts = len(kernel.attributes["owned_experts"]) if mapped else experts
    block_m, capacity = marlin_alignment_geometry(tokens, topk, experts, local_experts)
    aliases = {"moe_align": "routing_count_fill", "moe_count_and_sort": "routing_sort",
        "moe_align_small_batch": "routing_align_small", "locks_zero": "workspace_zero", "moe_sum": "topk_sum"}
    if name in aliases:
        name = aliases[name]
    blocks = -(-capacity // block_m)
    limits = ()
    fill_floor = 0.
    read_in_plan = False
    writes_final_output = False
    if name in ("routing_count_fill", "routing_sort"):
        from astermind.engine.compute.uni3sim.src.kernel.memory_moe_alignment import sm90_expert_alignment_ctas
        programs, limits = sm90_expert_alignment_ctas(name, launch, counts, block_m, capacity,
            physical_rows=rows)
        if name == "routing_count_fill":
            reads = 4 * rows
            writes = 4 * (capacity + blocks + experts + 2)
            if method == "two_step":
                fill_floor = 4 * capacity / hardware.moe_align_fill_bytes_per_s
        else:
            # Reread route IDs and use live expert prefixes from count/fill.
            prefixes = sum(count > 0 for count in counts)
            reads = 4 * (rows + prefixes)
            writes = 4 * (sum(counts) + prefixes)
            read_in_plan = True
    elif name == "routing_align_small":
        reads = 4 * rows
        writes = 4 * (capacity + blocks + 1)
        counters = launch.block_size - 256
        cells = counters * experts
        programs = ((1, (("sentinel_ID_fill", "write", 4 * capacity),
            ("private_counts_clear", "smem", 4 * cells), ("route_IDs", "read", 4 * rows),
            ("private_histogram", "smem", 8 * rows), ("expertwise_prefix", "smem", 12 * cells),
            ("padded_row_prefix", "compute_alu", 4 * experts), ("expert_IDs_and_post_pad", "write", 4 * (blocks + 1)),
            ("route_IDs_second_visit", "l2_cache", 4 * rows), ("private_rank_plus_prefix", "smem", 12 * rows),
            ("sorted_IDs", "write", 32 * rows))),)
        limits = ("small_route_private_histogram_and_prefix_source", "intra_CTA_fill_overlap_and_bank_order_unobserved")
    elif name == "workspace_zero":
        reads, writes = 0, 16 * hardware.num_compute_units
        programs = ((1, (("contiguous_INT32_lock_reset", "write", writes),)),)
    elif name in ("topk_sum", "topk_reduce"):
        from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import sm90_expert_reduction_programs
        if hidden % 8:
            raise ValueError("Marlin expert reduction requires contiguous vec8 output rows")
        programs, limits = sm90_expert_reduction_programs(launch, tokens * hidden, topk, kernel.dtype)
        reads, writes = 2 * rows * hidden, 2 * tokens * hidden
        read_in_plan = writes_final_output = True
    elif name == "situ_and_mul":
        from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import k3_situ_cta_stages
        programs = ((rows, k3_situ_cta_stages(intermediate, launch.block_size)),)
        reads, writes = 4 * rows * intermediate, 2 * rows * intermediate
        read_in_plan = True
        limits = ("SM90_CUDA13088_scalar_SiTU_reference",)
    elif name == "activation":
        from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import silu_cta_stages
        clamped = kernel.attributes["swiglu_limit"] is not None
        if launch.algorithm == "vllm_0_30_sm90_swiglu_limit_pad_aware":
            partitions = -(-intermediate // 1024)
            rows = _marlin_physical_tokens(kernel) * topk
            if (launch.grid != (min(rows, 256), partitions, 1)
                    or launch.block != (128, 1, 1)):
                raise ValueError("pad-aware SwiGLU requires its persistent source grid")
            ctas, columns = min(rows, 256) * partitions, -(-intermediate // partitions)
        elif launch.algorithm in ("vllm_0_30_sm90_source_moe_act_and_mul",
                "vllm_0_30_sm90_silu_mul_clamp_vec8"):
            vector = 8 if intermediate % 8 == 0 else 1
            if (launch.grid != (rows, 1, 1)
                    or launch.block != (min(intermediate // vector, 1024), 1, 1)):
                raise ValueError("rowwise SwiGLU requires one source CTA per routed row")
            ctas, columns = rows, intermediate
        else:
            raise ValueError(f"unknown SwiGLU launch algorithm: {launch.algorithm!r}")
        programs = ((ctas, silu_cta_stages(columns,
            kernel.dtype, has_clamp=clamped, threads=launch.block_size)),)
        reads, writes = 4 * rows * intermediate, 2 * rows * intermediate
        read_in_plan = True
        limits = ("native_clamped_activation_CTA_per_token" if clamped else "native_plain_activation_CTA_per_token",
            "native_BF16_vec8_conversion_issue_separate_execution_pipe_and_division_lowering_unbound"
            if kernel.dtype == "bf16" and intermediate % 8 == 0 else "clamp_cast_and_division_instruction_lowering_unbound")
    else:
        raise ValueError(f"unknown Marlin auxiliary stage {name!r}")
    if method in ("operator_roofline", "impl_aware_roofline"):
        from astermind.engine.compute.uni3sim.src.kernel.predictors.common import cta_program_peak, cta_program_roofline
        dram_bytes = gpu_cache_scope_dram_bytes(kernel, hardware, reads, writes,
            produced_read_bytes=reads if read_in_plan else 0,
            intermediate_write_bytes=0 if writes_final_output else writes)
        if method == "impl_aware_roofline":
            return cta_program_peak(launch, hardware, programs, dram_bytes=dram_bytes, limitations=limits)
        return cta_program_roofline(launch, hardware, programs, dram_bytes=dram_bytes)
    total, dispatch = sm90_cyclic_cta_program_time(launch, hardware, programs,
        kernel.variant, graph_replayed_launch(kernel))
    total = max(total, dispatch + fill_floor)
    return KernelCost(total, {name: total}, dispatch, name, {}, PredictionDiagnostics(
        {}, (), (), (), None, (name,), "partial", ("source_SM90_Marlin_auxiliary_CTA_sequence", *limits)))


_MARLIN_MATRICES = ("w1", "w2", "w13", "weighted_w2", "w2_with_router_weight")


def _marlin_matrix_geometry(kernel, launch, name):
    weighted = name not in ("w1", "w13")
    hidden, intermediate = kernel.shape["hidden"], kernel.shape["intermediate"]
    n, k = (hidden, intermediate) if weighted else (2 * intermediate, hidden)
    tm, tn, tk = (launch.tiling.tile_shape[key] for key in ("m", "n", "k"))
    return weighted, n, k, tm, tn, tk


def marlin_requires_lock_latency(kernel, launches):
    """A partial-column handoff exists exactly when a stripe cuts a K loop."""
    for name, launch in launches:
        if name in _MARLIN_MATRICES:
            _, n, k, tm, tn, tk = _marlin_matrix_geometry(kernel, launch, name)
            tiles = sum(-(-rows // tm) for rows in kernel.attributes["local_tokens_per_expert"])
            _, stripe = _marlin_stream_partition(tiles * (n // tn), k // tk, launch.grid_size)
            if stripe % (k // tk):
                return True
    return False


def _marlin_matrix_prediction(kernel, hardware, launch, name, method):
    """Grouped BF16×W4 W13/W2 with DP and Stream-K, FP32 lock reduction.

    Each persistent CTA streams packed B, scales and live A into a four-slot
    cp.async ring, decodes its four-bit format, rescales to BF16 and issues MMA.
    Loading independent panels overlaps the dequant/MMA consumer. L2/HBM
    ports and the longest dependent split reduction separately constrain it.
    """
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelCost, graph_replayed_launch
    from astermind.engine.compute.uni3sim.src.kernel.predictors.common import gpu_source_launch_timing
    counts = kernel.attributes["local_tokens_per_expert"]
    weighted, n, k, tm, tn, tk = _marlin_matrix_geometry(kernel, launch, name)
    sms, grid = hardware.num_compute_units, launch.grid_size
    valid = tuple(live for rows in counts if rows for live in
        (tm,) * (rows // tm) + ((rows % tm,) if rows % tm else ()))
    if not valid:
        # Each CTA reads the device's post-pad count before its empty return.
        from astermind.engine.compute.uni3sim.src.kernel.predictors.common import cta_program_roofline
        from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import sm90_cyclic_cta_program_time
        programs = ((grid, (("load_post_pad", "read", 4),)),)
        if method == "impl_aware_roofline":
            from astermind.engine.compute.uni3sim.src.kernel.predictors.common import cta_program_peak
            return cta_program_peak(launch, hardware, programs, dram_bytes=0, limitations=("rank_without_owned_rows",))
        if method == "operator_roofline":
            return cta_program_roofline(launch, hardware, programs)
        total, dispatch = sm90_cyclic_cta_program_time(launch, hardware, programs,
            kernel.variant, graph_replayed_launch(kernel))
        info = PredictionDiagnostics({}, (), (), (), None, (name,), "partial", ("rank_without_owned_rows",))
        return KernelCost(total, {name: total}, dispatch, name, {}, info)
    tiles = len(valid)
    rows = sum(valid)
    nk, kk = n // tn, k // tk
    total = tiles * nk
    tail, stripe = _marlin_stream_partition(total, kk, grid)
    # Every CTA executes an equal number of data-parallel tiles, then a
    # contiguous interval of the flattened tail. CTA0's SM has the maximal
    # cyclic panel count because only the last interval can be truncated.
    prefix_per_cta = (total - tail) // grid
    scratch = dsv4_marlin_scratch_census(valid, block_m=tm, size_n=n, size_k=k,
        thread_k=tk, thread_n=tn, grid_blocks=grid)
    meta = dsv4_marlin_metadata_source_work(valid, block_m=tm, size_n=n, size_k=k, thread_k=tk,
        thread_n=tn, grid_blocks=grid, mul_topk_weights=weighted)
    tiles_and_reductions = dsv4_marlin_tile_source_work(valid, block_m=tm, size_n=n,
        size_k=k, thread_k=tk, thread_n=tn, grid_blocks=grid)
    split_columns = 0
    largest_split = 1
    for col in range(tail):
        pieces = ((col + 1) * kk - 1) // stripe - col * kk // stripe + 1
        if pieces > 1:
            split_columns += 1
            largest_split = max(largest_split, pieces)
    acquires = scratch["extra_partial_count"] + split_columns
    # GPU-scope acquire load and release/increment (or final reset).
    # Additional spin polls and fence issue depend on actual arrival order.
    lock_bytes = 2 * 32 * acquires
    int4 = "routed_weight_dtype" in kernel.attributes and kernel.attributes["routed_weight_dtype"] == "int4"
    scale_width = 2 if int4 else 1
    matrix_bytes = n * k // 2 + scale_width * n * k // 32
    meta_bytes = sum(meta[key] for key in ("sorted_ids_source_global_read_bytes", "topk_weights_source_global_read_bytes",
        "expert_id_uniform_role_read_bytes", "post_pad_uniform_entry_read_bytes"))
    a_read = tiles_and_reductions["activation_global_read_bytes"]
    read = tiles * matrix_bytes + a_read + meta_bytes + scratch["read_bytes"] + lock_bytes // 2
    write = 2 * rows * n + scratch["write_bytes"] + lock_bytes // 2
    # Count each referenced weight once before applying the cache scope.
    # Repeated N-tile reads of A, weight revisits and FP32 scratch can hit L2.
    active = sum(row > 0 for row in counts)
    if weighted:
        input_rows = rows
    elif kernel.variant == "kimi_k3_marlin_experts":
        # K3 selects distinct experts per token. Concentrated remote routes
        # can force a local W13 read on every token even at low local load.
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import rank_input_rows_lower_bound
        input_rows = rank_input_rows_lower_bound(
            kernel.shape["tokens"], kernel.shape["topk"], kernel.attributes["tokens_per_expert"], counts)
    else:
        input_rows = max(max(counts), -(-rows // kernel.shape["topk"]))
    unique_a = 2 * k * input_rows
    cold_read = active * matrix_bytes + unique_a + 4 * (rows + tiles + 1) + (4 * rows if weighted else 0)
    cold_write = 2 * rows * n
    words, scale_words = tk * tn // 8, tk * tn // (32 * 4)
    # Compiling the two source dequant<BF16x2,E2M1,false> calls and scale()
    # for one packed word at SM90/nvcc12.1 yields 15 shift/mask/merge and
    # eight HMUL2.BF16 instructions. Four shifts/masks unpack four scales.
    if int4:
        # v0.30 dequant<nv_bfloat162,kU4B8,false>: each half-word uses
        # two LOP3, a shift and two packed subtracts. Two halves per word
        # plus the outer shift. Four packed multiplies apply BF16 scales.
        integer = 7 * words
    else:
        integer = 15 * words + 4 * scale_words
    scalar = (tiles_and_reductions["threadblock_fp32_additions"] + scratch["fp32_additions"]
        + (rows * n if weighted else 0))
    if method in ("operator_roofline", "impl_aware_roofline"):
        # The compiled W13 and W2 tiles fix padded MMA work, E2M1 decoding,
        # FP32 reductions, repeated L2 operand reads and split-K scratch.
        # HBM compulsory data uses distinct input panels and final output.
        panels = total * kk
        demand = {"compute_tensor": 2 * tiles * tm * n * k, "compute_fma": scalar,
            "compute_alu": panels * integer, "compute_sfu": 0, "compute_vector": 0, "compute_reduction": 0}
        # Routing outputs and W2's activation input come from earlier launches.
        in_plan_reads = 4 * (rows + tiles + 1) + (unique_a if weighted else 0)
        if method == "impl_aware_roofline":
            from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import stage_peak
            # One CTA owns the full DP prefix assigned to it and at
            # most one contiguous stripe. No SM assignment is assumed.
            busiest = prefix_per_cta * kk + stripe
            per_panel = {"compute_tensor": 2 * tm * tn * tk, "compute_alu": integer,
                         "warp_issue": (integer + 8 * words) / 32}
            dram = gpu_cache_scope_dram_bytes(kernel, hardware, cold_read, cold_write,
                produced_read_bytes=in_plan_reads, intermediate_write_bytes=cold_write)
            # At least one shared-memory ingress per asynchronous operand
            # copy. Register reloads and reduction traffic remain unbound.
            return stage_peak(hardware, {**demand, "warp_issue": panels * per_panel["warp_issue"],
                "smem": tiles * matrix_bytes + a_read,
                "l2_read": read, "l2_write": write, "dram": dram}, blocks=grid,
                block_max={role: busiest * amount for role, amount in per_panel.items()},
                limitations=("marlin_compiled_tile_bound_without_lock_wait_or_register_spills",))
        floor = gpu_cache_scope_roofline(kernel, hardware, demand, cold_read, cold_write,
            produced_read_bytes=in_plan_reads, intermediate_write_bytes=cold_write)
        issue_peak = hardware.roofline_sm_resource_peak_per_s("warp_issue", min(grid, sms))
        rates = hardware.memory_subsystem
        resources = {**floor.t_per_resource,
            "l2_read_floor": read / rates["roofline_l2_read_peak_bytes_per_s"],
            "l2_write_floor": write / rates["roofline_l2_write_peak_bytes_per_s"],
            "dequant_warp_issue_floor": panels * (integer + 8 * words) / (32 * issue_peak)}
        limiting = max(resources, key=resources.__getitem__)
        return dataclasses.replace(floor, t_total_s=resources[limiting], t_per_group={name: resources[limiting]},
            t_per_resource=resources, bottleneck_group=limiting)
    hot_panels = (grid // sms) * prefix_per_cta * kk + sum(
        max(0, min(stripe, tail * kk - cta * stripe)) for cta in range(0, grid, sms))
    l2 = hardware.resource_by_role("l2_cache").capacity
    memory = max((read + write) / l2, (cold_read + cold_write) / hardware.resource_by_role("dram").capacity,
        cold_read / (hardware.dram_read_capacity_per_clk * hardware.nominal_dram_freq_hz),
        cold_write / (hardware.dram_write_capacity_per_clk * hardware.nominal_dram_freq_hz))
    smem = hardware.resource_by_role("smem").capacity / sms
    alu = hardware.resource_by_role("compute_alu").capacity / sms
    issue = hardware.resource_by_role("warp_issue").capacity / sms
    tensor = hardware.resource_by_role("compute_tensor").capacity / sms
    fma = hardware.resource_by_role("compute_fma").capacity / sms
    unpack = max(integer / alu, (integer + 8 * words) / (32 * issue))
    mma = 2 * tm * tk * tn / tensor
    local_load = (tk * tn // 2 + scale_width * tk * tn // 32 + 2 * tk * rows / tiles) / smem
    # Three panels can be prefetched before the first consume. With
    # homogeneous panels, a producer/consumer recurrence reduces to one
    # fill, one drain, and a steady-state max of their service intervals.
    local = local_load + unpack + mma + (hot_panels - 1) * max(local_load, unpack + mma)
    local += scalar / (fma * min(grid, sms))
    # One column's independent partial MMA programs can run concurrently,
    # but the predecessor's release must be seen before the next scratch
    # reload/add/store. No output atomicAdd is issued by these two wrappers.
    local_scratch = 4 * tm * tn
    split_chain = ((largest_split - 1) * (hardware.l2_latency_ns * 1e-9 + 2 * local_scratch / l2
        + tm * tn / fma) + min(stripe, kk) * max(local_load, unpack + mma)) if split_columns else 0.
    dispatch, floor = gpu_source_launch_timing(launch, hardware, kernel.variant, graph_replayed_launch(kernel))
    duration = max(dispatch + max(memory, local, split_chain) + hardware.dram_latency_ns * 1e-9, floor)
    info = PredictionDiagnostics({}, (), (), (), None, (name,), "partial", (
        "native_SM90_group32_cp_async_MMA_and_CTA_StreamK_FP32_scratch",
        "caller_compiler_candidates_unverified_runtime_binary" if "modular_marlin_source" in kernel.attributes
        else "plan_declared_EP_off_group32_layout_selected_without_a_caller_compiler_reference"
        if "marlin_matrix_reference" not in kernel.attributes
        else "vllm030_nvcc121_static_candidate_build_unobserved_runtime_binary",
        "compulsory_HBM_expert_residency_cyclic_CTA_assignment_and_lock_spin_unobserved",
        "register_spills_and_additional_lock_polling_unpriced"))
    return KernelCost(duration, {name: duration}, dispatch, name, {}, info)


def _marlin_source_prediction(kernel, hardware, method):
    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import has_v4_marlin_matrix_plan, selected_source_launches

    launches = selected_source_launches(kernel, hardware)
    if not launches or not ({"marlin_matrix_reference", "modular_marlin_source"} & kernel.attributes.keys()
            or has_v4_marlin_matrix_plan(kernel, hardware)):
        raise NotImplementedError("Marlin physical pricing requires source-bound W13 and weighted W2 matrix launches")
    stages = []
    for name, launch in launches:
        if name in _MARLIN_MATRICES:
            prediction = _marlin_matrix_prediction(kernel, hardware, launch, name, method)
        else:
            prediction = _marlin_auxiliary_prediction(kernel, hardware, name, launch, method)
        stages.append((name, prediction))
    return sum_serial_kernel_costs(stages)


def _model(
        kernel: KernelSpec, hardware, *, attach_pipeline: bool = True, prepared_paths=None,
        issued_only: bool = False,
        ) -> Tuple[PredictionInput, float]:
    if (kernel.variant == "routed_experts" and "mathematical_program" in kernel.attributes
            and kernel.attributes["mathematical_program"] == "sglang_0_5_19_fp8_fused_shared_swiglu_v1"):
        raise NotImplementedError("SGLang0.5.19 mathematical experts have no native launch/resource schedule")
    if kernel.variant == "kimi_k3_marlin_experts":
        raise NotImplementedError("K3 Marlin native launch and resource schedule remain unbound")
    _validate_expert_parallel_launch(kernel)
    if kernel.variant.lower() == "routed_experts":
        return _routed_experts_model(kernel, hardware)
    if _is_fp8_block_launch(kernel):
        return _fp8_block_model(kernel, hardware)
    variant, _, projection_k, projection_n = _projection(kernel)
    _, local_counts = _routing(kernel)
    _, tile_n, _ = _tile(kernel)
    memory_model = hardware.kernel_memory_model
    if memory_model == "npu_tile":
        cann_tensor_work = _cann_grouped_matmul_work(kernel)
        # GroupedMatmul's source order and the physical shared-L2 capacity
        # determine the requests that escape to DRAM.  Preserve that
        # source-derived residency accounting in the compressed analytical
        # envelope; replacing it with a unique-footprint lower bound erases
        # the repeated operand traffic of populated expert tiles.
        cann_residency = _cann_grouped_operand_residency(
            kernel, cann_tensor_work, hardware)
        cann_traffic = _cann_grouped_matmul_traffic(
            kernel, cann_tensor_work, cann_residency)
        gpu_traffic = None
        l2_total = cann_traffic.l2_total_bytes
        dram_bytes = cann_traffic.dram_total_bytes
        compulsory = dram_bytes
    elif memory_model == "gpu_mshr":
        if issued_only:
            _gpu_group_size(kernel)
        gpu_traffic, assigned_tiles, valid_rows = _gpu_traffic_and_tiles(
            kernel, hardware, issued_only=issued_only)
        if not assigned_tiles:
            # A rank with no accepted assignments still launches the whole
            # grid. Each CTA reads num_tokens_post_padded and returns.
            from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import filters_nonlocal_experts, native_grouped_control_read_bytes
            if not filters_nonlocal_experts(kernel) or gpu_traffic.l2_total_bytes:
                raise ValueError("empty expert assignment requires a filtered rank with no operand traffic")
            ingress, unique = native_grouped_control_read_bytes(kernel)
            demand = build_forward_demand(ingress, unique, False, {})
            demand["smem"] = 0
            inp = build_aggregate_gpu_input(kernel, hardware, demand, write_l2_bytes=0,
                write_dram_bytes=0, issued_only=issued_only,
                limitations=("filtered_rank_reads_only_padded_count_before_early_return",))
            control, = inp.memory_paths
            inp = dataclasses.replace(inp, memory_paths=(dataclasses.replace(control, name="routing_control_read"),))
            return dataclasses.replace(inp, phase_ledger=_grouped_matmul_phase_ledger(inp)), unique
        l2_total = gpu_traffic.l2_total_bytes
        dram_bytes = gpu_traffic.dram_total_bytes
        compulsory = gpu_traffic.compulsory_bytes
        cann_tensor_work = None
        cann_traffic = None
        cann_residency = None
    else:
        raise ValueError(f"unknown kernel_memory_model: {memory_model!r}")

    routed_rows = float(sum(local_counts))
    if cann_tensor_work is None:
        tile_m, tile_n, tile_k = _tile(kernel)
        populated_m_tiles = len(valid_rows)
        # Triton masks operand loads and output stores at the logical M/N
        # boundaries, but tl.dot still issues the complete tile.  Price the
        # physical MMA fragments rather than only the unpadded routed rows.
        # Masked K-tail loads supply zeros but still execute a complete dot.
        tensor_flops = float(grouped_dot_operations(
            populated_m_tiles, tile_m, tile_n, tile_k, projection_k, projection_n))
    else:
        tensor_flops = float(cann_tensor_work.tensor_operations)
    routed_weight_scale_operations = _source_routed_weight_scale_operations(
        kernel, routed_rows=routed_rows, projection_n=projection_n)
    flops = {
        "compute_tensor": tensor_flops,
        "compute_fma": 0.0,
        "compute_alu": routed_weight_scale_operations,
        "compute_sfu": 0.0,
    }
    validated_l2_miss_rate(dram_bytes, l2_total)
    demand = build_forward_demand(l2_total, dram_bytes, False, flops)
    active_workgroups = None
    if memory_model == "gpu_mshr":
        # max-EM reserves expert padding that need not be populated. Triton
        # returns before operand loads/MMA/stores beyond num_tokens_post_padded.
        # Use the same actual routing census as traffic and tensor work for
        # capacity; retain the original physical launch in PredictionInput.
        # Foreign routes issue stores but cannot feed a local matrix pipe.
        # With no local routes the populated grid still executes zero stores.
        rank_projection = _aligned_rank_projection(kernel, hardware)
        if rank_projection:
            # write_zeros_to_output stores a masked constant and returns
            # before the dot. Only local matrices use the staging proxy.
            # Scalar router loads and all global stores retain their paths.
            local_output = routed_rows * projection_n * kernel.shape["dtype_bytes"]
            demand["smem"] = 2 * (gpu_traffic.activation_l2_read_bytes
                                 + gpu_traffic.weight_l2_read_bytes + local_output)
        active_tiles = populated_m_tiles if (issued_only or rank_projection) and populated_m_tiles else assigned_tiles
        active_workgroups = active_tiles * math.ceil(projection_n / tile_n)
    eta, wave_efficiency, active_units = (
        launch_wave_geometry(
            kernel, hardware, active_workgroups=active_workgroups)
    )
    dram_efficiency = 1.0 if issued_only else hardware.dram_protocol_efficiency_l1cached
    if memory_model == "npu_tile":
        pass
    elif memory_model == "gpu_mshr":
        n_tiles = math.ceil(projection_n / tile_n)
        if kernel.launch.grid_size % n_tiles:
            raise ValueError(
                "FUSED_MOE launch grid must be divisible by N-tile count")
    else:
        raise AssertionError(
            f"unhandled FUSED_MOE memory model: {memory_model!r}")

    if memory_model == "npu_tile":
        launch_task_kind = "aic"
        include_launch_floor, launch_limitations = (
            npu_launch_floor_contract(hardware, launch_task_kind))
        support_level = "aggregate_only"
        limitations = (
            "aic_grouped_matmul_dram_residency_uses_source_order_lru",
            "aic_output_writeback_dram_residency_unavailable",
            "aic_store_fixpipe_tile_lifecycle_unavailable",
            "aic_read_write_transaction_split_unavailable",
            "mte_transaction_geometry_unavailable",
            "memory_first_request_latency_unavailable",
            "mte2_descriptor_and_credit_evidence_unavailable",
            "workload_producer_independence_unavailable",
        ) + launch_limitations
    elif memory_model == "gpu_mshr":
        launch_task_kind = "generic"
        include_launch_floor = True
        support_level = "aggregate_only"
        limitations = gpu_partial_limitations(
            hardware,
            "moe_gather_service_class_not_separated",
            "moe_physical_worker_assignment_unavailable",
            "moe_l2_residency_order_unavailable",
            "moe_load_compute_store_buffer_lifecycle_unavailable",
            "moe_early_return_metadata_service_unmodeled",
        )
        if _gpu_uses_naive_assignment(kernel):
            limitations += (
                "moe_naive_assignment_preserves_one_matrix_tile_per_route",
                "moe_naive_token_order_expert_ids_unbound_compulsory_dram_lower_bound",)
        elif any(local_counts):
            limitations += ((
                "moe_cache_replay_uses_observed_resident_capacity_in_uniform_k_waves"
                if _gpu_observed_resident_ctas(kernel, hardware) is not None else
                "moe_cache_replay_one_cta_window_without_complete_resource_observation"),)
            if rank_projection:
                limitations += ("moe_cache_replay_compacts_local_tiles_without_foreign_zero_stores",
                                "moe_shared_staging_approximated_by_local_matrix_bytes",)
                if variant == "w1":
                    limitations += ("moe_rank_input_reuse_bounded_by_expert_counts_without_token_ids",)
    else:
        raise AssertionError(
            f"unhandled FUSED_MOE memory model: {memory_model!r}")

    if memory_model == "npu_tile":
        if cann_tensor_work is None:
            raise AssertionError("CANN GroupedMatmul work is missing")
        if cann_traffic is None:
            raise AssertionError("CANN GroupedMatmul physical traffic is missing")
        if cann_residency is None:
            raise AssertionError("CANN GroupedMatmul residency is missing")
        return (
            _cann_grouped_matmul_analytical_input(
                kernel,
                hardware,
                demand_per_resource=demand,
                eta=eta,
                wave_efficiency=wave_efficiency,
                active_units=active_units,
                include_dispatch_overhead=include_launch_floor,
                limitations=limitations,
                traffic=cann_traffic,
                work=cann_tensor_work,
                residency=cann_residency,
                attach_pipeline=attach_pipeline,
            ),
            compulsory,
        )
    if gpu_traffic is None:
        raise AssertionError("GPU grouped-GEMM traffic is missing")
    compute_demands, memory_paths = initial_device_demands(
        demand, hardware, eta, wave_efficiency, active_units, launch_task_kind)
    inp = PredictionInput(
        demand_per_resource=demand,
        eta=eta,
        wave_efficiency=wave_efficiency,
        active_units=active_units,
        sm_freq_hz=hardware.nominal_sm_freq_hz,
        dram_freq_hz=hardware.nominal_dram_freq_hz,
        grid_size=kernel.launch.grid_size,
        work_blocks=active_workgroups,
        block_size=kernel.launch.block_size,
        launch_grid=kernel.launch.grid,
        launch_block=kernel.launch.block,
        variant=variant,
        mem_model=memory_model,
        compute_demands=compute_demands,
        memory_paths=memory_paths,
        pipeline_plan=None,
        launch_task_kind=launch_task_kind,
        include_dispatch_overhead=include_launch_floor,
        dram_capacity_multiplier=dram_efficiency,
        support_level=support_level,
        limitations=limitations,
    )
    if l2_total > 0:
        inp = _split_gpu_grouped_gemm_memory_paths(inp, gpu_traffic)
        if rank_projection and active_tiles != assigned_tiles:
            # The matrix and its A/B reads have only local producers.
            # Every populated block, including foreign experts, stores C.
            output_units = min(assigned_tiles * n_tiles, hardware.num_compute_units)
            inp = dataclasses.replace(inp, memory_paths=tuple(
                dataclasses.replace(path, source=dataclasses.replace(path.source, active_units=output_units))
                if path.name == "output_write" else path for path in inp.memory_paths))
    if issued_only:
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import has_prepared_bf16_projection
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe_naive import has_h200_bf16_controls
        if has_h200_bf16_controls(kernel):
            inp = _grouped_peak_issue_work(inp, kernel, hardware)
        elif populated_m_tiles and has_prepared_bf16_projection(kernel):
            inp = _prepared_expert_operands(inp)
        return _finish_grouped_projection(inp, kernel, hardware, compulsory, issued_only=True)

    nvidia_source_service = _nvidia_source_depth_operand_service(
        kernel, hardware)
    pipeline_plan = (
        None
        if (nvidia_source_service is not None
            and nvidia_source_service.service in _SOURCE_COMPLETION_SERVICES)
        else (
            _gpu_grouped_gemm_pipeline_envelope(
                kernel, hardware, gpu_traffic)
            or _metax_grouped_operand_pipeline_envelope(
                kernel, hardware, gpu_traffic)))
    structured = _apply_h200_fused_moe_w2_active_sm_clock(
        inp, kernel, hardware)
    structured = _apply_metax_bm32_fused_moe_mma_occupancy(
        structured, kernel, hardware)
    if l2_total > 0:
        tm, tn, tk = _tile(kernel)
        depth = kernel.launch.tiling.pipeline_depth
        parameters = kernel.launch.parameters
        # Only rank-local routes issue operand reads. Nonlocal zero-fill
        # output remains in the original write path and cannot qualify a
        # cold B-read mechanism for an empty local expert rank.
        if (depth is not None and valid_rows
                and all(1 <= row <= tm for row in valid_rows)
                and "dynamic_shared_memory_bytes" in parameters
                and parameters["dynamic_shared_memory_bytes"]
                == depth * (tm + tn) * tk * _gpu_operand_element_bytes(kernel)):
            structured = attach_finite_async_copy_progress_floor(
                structured, hardware, read_path_name="weight_read",
                dtype=kernel.dtype, tile_m=tm, tile_k=tk,
                panel_bytes=tn * tk * _gpu_operand_element_bytes(kernel),
                buffer_slots=depth,
                # The EP1 source may add a competing coalesced-copy
                # floor below. Only extract a sole, complete service.
                prepared_paths=(prepared_paths if kernel.attributes["expert_parallel_size"] != 1 else None),
                row_stride_bytes=projection_k * _gpu_operand_element_bytes(kernel))
            progress_residents=_gpu_observed_resident_ctas(kernel,hardware)
            if (progress_residents is None and parameters['dynamic_shared_memory_bytes']
                    > hardware.max_smem_per_unit_bytes/2):
                # Preserve the old shared-only proof for legacy callers.
                progress_residents=1
            progress_available = False
            if progress_residents is not None:
                prefix = coalesced_copy_name(kernel.launch.block_size, depth,
                    tn * tk * _gpu_operand_element_bytes(kernel), progress_residents, "")
                progress_available = any(s.service.startswith(prefix) for s in hardware.memory_access_class_services)
            if (kernel.attributes["expert_parallel_size"] == 1
                    and not _gpu_uses_naive_assignment(kernel)
                    and progress_available):
                requesting, unique, maximum = _expert_weight_topology(kernel, hardware, progress_residents)
                structured = attach_coalesced_async_copy_progress_floor(
                    structured,hardware,read_path_name="weight_read",dtype=kernel.dtype,
                    tile_m=tm,tile_k=tk,panel_bytes=tn*tk*_gpu_operand_element_bytes(kernel),
                    buffer_slots=depth,row_stride_bytes=projection_k*_gpu_operand_element_bytes(kernel),
                    requesting_B_bytes=requesting,unique_B_bytes=unique,maximum_fanout=maximum,
                    resident_ctas_per_unit=progress_residents)
        if routed_rows > 0:
            structured = _attach_gpu_gather_service(
                structured,
                kernel,
                hardware,
                traffic=gpu_traffic,
                nvidia_source_depth_service=nvidia_source_service,
                routed_rows=routed_rows,
                projection_k=projection_k,
                projection_n=projection_n,
                element_bytes=_gpu_operand_element_bytes(kernel),
            )
    if structured.pipeline_plan is not pipeline_plan:
        structured = dataclasses.replace(structured, pipeline_plan=pipeline_plan)
    structured = _attach_prepared_expert_operand_pipeline(structured, kernel, hardware)
    if pipeline_plan is None:
        structured = _attach_resident_operand_pipeline(structured, kernel, hardware)
    return _finish_grouped_projection(structured, kernel, hardware, compulsory)


def _finish_grouped_projection(structured, kernel, hardware, compulsory, *, issued_only=False):
    """Keep source instructions, control reads and the router in both projections."""
    preparation_operations = 0.0
    if "matmul_post_wait_matrix_preparation_issue_from_source" in structured.limitations:
        preparation = observed_fused_moe_matrix_preparation_issue(kernel, hardware,
            assignment_mode="naive" if _gpu_uses_naive_assignment(kernel) else "aligned")
        if preparation is None or structured.work_blocks is None:
            raise ValueError("source-bound matrix preparation lost its physical work contract")
        _, _, projection_k, _ = _projection(kernel)
        _, _, tile_k = _tile(kernel)
        count, _ = preparation
        preparation_operations = float(count * structured.work_blocks
            * math.ceil(projection_k/tile_k)
            * math.ceil(kernel.launch.block_size/hardware.parallel_width))
    conversion_operations = 0.0
    if "matmul_output_packed_conversion_issue_from_compiled_source" in structured.limitations:
        per_task_conversion = source_fused_moe_output_conversion_warp_instructions(
            kernel, hardware)
        if per_task_conversion is None or structured.work_blocks is None:
            raise ValueError("compiled output conversion lost its physical work contract")
        conversion_operations = float(structured.work_blocks * per_task_conversion)
    structured, control_compulsory = _add_grouped_routing_control_reads(
        structured, kernel, hardware, issued_only=issued_only)
    compulsory += control_compulsory
    structured = dataclasses.replace(structured,
        phase_ledger=_grouped_matmul_phase_ledger(structured,
            matrix_preparation_issue_operations=preparation_operations,
            output_conversion_issue_operations=conversion_operations))
    structured, router_compulsory = _attach_gpu_bf16_w2_router_epilogue(
        structured, kernel, hardware, issued_only=issued_only)
    compulsory += router_compulsory
    return structured, compulsory


def _separate_expert_service(predictor, work, kernel):
    if (type(predictor) is not FusedMoEPredictor
            or predictor._cached_resource_kernel is not kernel
            or not predictor._prepared_paths or work.execution_time_floor_ns is None):
        return work, None
    service, = predictor._prepared_paths
    return dataclasses.replace(work, execution_time_floor_ns=None), service


class FusedMoEPredictor(KernelPredictor):
    kind = KernelType.FUSED_MOE

    def __init__(self):
        self._cached_resource_kernel = None
        self._cached_resource_hardware = None
        self._cached_resource_value = None
        self._prepared_paths = []

    def analytical_without_launch(self, kernel: KernelSpec, hardware):
        if (kernel.variant == "routed_experts" and "mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] == "flashinfer_0_6_18_sm90_cutlass_block_fp8_ep"):
            from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe_cutlass_fp8 import predict_cutlass_ep
            return predict_cutlass_ep(kernel, hardware, method="two_step")
        if (kernel.variant == "kimi_k3_marlin_experts" and kernel.source_launches is not None
                and hardware.supports_source_contract(
                    kimi_marlin_launch_contract(kernel.attributes["expert_parallel_size"]))):
            return _marlin_source_prediction(kernel, hardware, "two_step")
        if kernel.variant == "routed_experts" and "mathematical_program" in kernel.attributes:
            prepared = _prepared_ep_reference_prediction(kernel, hardware, "two_step")
            if prepared is not None:
                return prepared
        if (kernel.variant == "routed_experts" and "mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] == "sglang_0_5_19_fp8_fused_shared_swiglu_v1"):
            return dataclasses.replace(self.roofline_without_launch(kernel, hardware),
                bottleneck_group="analytical_sglang_source")
        if (kernel.variant == "kimi_k3_marlin_experts"
                or (kernel.variant == "routed_experts" and "mathematical_program" in kernel.attributes)):
            prediction = self.roofline_without_launch(kernel, hardware)
            return dataclasses.replace(prediction, bottleneck_group="analytical_marlin_source")
        return super().analytical_without_launch(kernel, hardware)

    def resource_input(self, kernel: KernelSpec, hardware):
        if (kernel.variant == "routed_experts" and "mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] == "sglang_0_5_19_fp8_fused_shared_swiglu_v1"):
            raise NotImplementedError("SGLang0.5.19 mathematical experts have no native launch/resource schedule")
        if (kernel.variant == "routed_experts" and "mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] == "kimi_ep_marlin_swiglu_v1"):
            raise NotImplementedError("Kimi mathematical expert shards have no native launch/resource schedule")
        from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import _retain_public_resource_input
        value = _routed_public_resource_input(self, kernel, hardware)
        _retain_public_resource_input(kernel, hardware, value)
        return value

    def forward_resource_input(self, kernel: KernelSpec, hardware):
        # The prepared caller supplies logical matrix views and routing.
        # Unbound Forward can derive the same work from its numeric contract.
        # Explicit storage and outer producers keep their full validation.
        from contextvars import copy_context
        from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import _PREDICTION_MEMORY_BINDINGS
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import (
            _SOURCE_WORK, fused_moe_source_work, has_prepared_bf16_projection, prepared_bf16_projection_work)
        context = copy_context()
        unbound = _PREDICTION_MEMORY_BINDINGS not in context
        if not unbound:
            invocation = context[_PREDICTION_MEMORY_BINDINGS]
            unbound = (invocation is not None and invocation.implicit
                and invocation.kernel is kernel and invocation.bindings is None)
        if (type(kernel) is KernelSpec and type(hardware) is HWSpec
                and hardware.hardware_id == kernel.hardware_id
                and has_prepared_bf16_projection(kernel)
                and hardware.prepared_moe_operand_resources is not None
                and unbound and _SOURCE_WORK not in context):
            from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import _retain_public_resource_input
            with fused_moe_source_work(kernel, prepared_bf16_projection_work(kernel)):
                value = self._resource_input(kernel, hardware)
            _retain_public_resource_input(kernel, hardware, value)
            return value
        return self.resource_input(kernel, hardware)

    @staticmethod
    def _expert_work(kernel, hardware):
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import _grouped_forward_demand, has_native_grouped_moe_analytical_work
        if has_native_grouped_moe_analytical_work(kernel, hardware):
            return _grouped_forward_demand(kernel, hardware)
        from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import fused_moe_memory_access_program, implicit_prediction_source
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import has_prepared_bf16_projection, prepared_bf16_projection_work
        from astermind.engine.compute.uni3sim.src.kernel.memory_path_solver import fused_moe_source_demands
        prepared = has_prepared_bf16_projection(kernel)
        if prepared and implicit_prediction_source(kernel):
            return prepared_bf16_projection_work(kernel)
        work = fused_moe_source_demands(fused_moe_memory_access_program(kernel, hardware))
        return prepared_bf16_projection_work(kernel, work) if prepared else work

    def _grouped_input(self, kernel, hardware, *, issued_only):
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import fused_moe_source_work

        with fused_moe_source_work(kernel, self._expert_work(kernel, hardware)):
            if issued_only:
                return _model(kernel, hardware, issued_only=True)
            return self._resource_input(kernel, hardware)

    def cann_expert_peak(self, kernel, hardware):
        """Count source-issued BF16 Cube fragments and physical operand reads."""
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import fused_moe_source_work
        from astermind.engine.compute.uni3sim.src.kernel.predictors.peak import stage_peak

        with fused_moe_source_work(kernel, self._expert_work(kernel, hardware)):
            work = _cann_grouped_matmul_work(kernel)
            _cann_grouped_k_program(kernel)
            residency = _cann_grouped_operand_residency(kernel, work, hardware)
            traffic = _cann_grouped_matmul_traffic(kernel, work, residency)
            _, _, k, n = _projection(kernel)
            _, counts = _routing(kernel)
            bm, bn, _ = _tile(kernel)
            busiest = _cann_peak_worker_operations(work, counts, k, n, bm, bn)
        # Each AIC scans the same int64 list. Only its distinct bytes
        # cross the cold external interface. A scan request is not a FLOP.
        group_bytes = 8 * work.expert_group_count
        demand = {"compute_tensor": work.tensor_operations,
                  "dram": traffic.dram_total_bytes + group_bytes,
                  "l2_cache": traffic.l2_total_bytes + group_bytes * work.worker_count}
        return stage_peak(hardware, demand, blocks=work.worker_count, task_kind="aic",
            block_max={"compute_tensor": busiest},
            limitations=("aic_grouped_matmul_dram_residency_uses_source_order_lru",
                         "aic_output_writeback_dram_residency_unavailable",
                         "aic_grouped_scan_control_latency_unmodeled"))

    def cann_expert_roofline(self, kernel, hardware):
        """Contract packed rows and count each external matrix once."""
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import fused_moe_source_work

        if "roofline_memory_scope" in kernel.attributes:
            raise NotImplementedError("explicit grouped projection cache scope requires a GPU source and directional L2 bounds")
        with fused_moe_source_work(kernel, self._expert_work(kernel, hardware)):
            work = _cann_grouped_matmul_work(kernel)
            _cann_grouped_k_program(kernel)
            _, _, k, n = _projection(kernel)
            traffic = _cann_grouped_matmul_traffic(kernel, work)
        demand = build_forward_demand(0, 0, False, {"compute_tensor": 2 * work.routed_rows * k * n})
        return prediction_from_ns(roofline_ns(demand, hardware, traffic.dram_total_bytes), "operator_roofline")

    def grouped_expert_roofline(self, kernel, hardware):
        """Contract valid local routes and read each external matrix only once."""
        from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import public_resource_input_observation_active
        _validate_expert_parallel_launch(kernel)
        if public_resource_input_observation_active():
            from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import _gpu_memory_timing_gap
            if (_gpu_memory_timing_gap(kernel, hardware) is None
                    and expert_matrix_parameter_gap(kernel, hardware, "two_step") is None):
                self.forward_resource_input(kernel, hardware)
        work = self._expert_work(kernel, hardware)
        _, input_rows, k, n = work["projection"]
        _gpu_group_size(kernel)
        _gpu_projection_grid(kernel, n, *_tile(kernel))
        global_counts, counts = work["routing"]
        rows = sum(counts)
        if kernel.attributes["expert_parallel_size"] > 1:
            from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import fused_moe_routed_tokens
            input_rows = _rank_projection_input_rows(kernel, fused_moe_routed_tokens(kernel), global_counts, counts)
        weights = sum(c > 0 for c in counts) * k * n
        router = work["router_weight_compulsory_bytes"]
        reads = (input_rows * k + weights) * _gpu_operand_element_bytes(kernel) + router
        output_rows = _gpu_projection_output_rows(kernel, sum(global_counts), rows)
        writes = output_rows * n * kernel.shape["dtype_bytes"]
        # The native mask, sorted-ID workspace and padded dot lanes are
        # implementation work. The selected router multiply is useful work.
        operations = {"compute_tensor": 2 * rows * k * n}
        if router:
            role = ("compute_fma" if _source_routed_weight_program(kernel) is None
                    or _has_h200_fp32_router_epilogue(kernel) else "compute_alu")
            operations[role] = rows * n
        demand = build_forward_demand(0, 0, False, operations)
        if not hardware.supports_source_contract("maca_grouped_expert_control_reads"):
            return gpu_cache_scope_roofline(kernel, hardware, demand, reads, writes)
        if "roofline_memory_scope" in kernel.attributes:
            raise NotImplementedError("explicit grouped projection cache scope requires a GPU source and directional L2 bounds")
        return prediction_from_ns(roofline_ns(demand, hardware, reads + writes), "operator_roofline")

    def grouped_expert_peak(self, kernel, hardware):
        inp, _ = self._grouped_input(kernel, hardware, issued_only=True)
        return PerformanceFormula(hardware).predict_kernel(_with_graph_regime(inp, kernel))

    def cutlass_fp8_expert_peak(self, kernel, hardware):
        from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe_cutlass_fp8 import predict_cutlass_ep
        return predict_cutlass_ep(kernel, hardware, method="impl_aware_roofline")

    def fp8_expert_peak(self, kernel, hardware):
        with _fp8_source_work(kernel, hardware):
            inp, _ = _fp8_block_model(kernel, hardware, issued_only=True)
        return PerformanceFormula(hardware).predict_kernel(_with_graph_regime(inp, kernel))

    def fp8_expert_roofline(self, kernel, hardware):
        """Useful FP8 contractions with FP32 block scaling and a masked BF16 output."""
        _validate_fp8_operands(kernel, hardware)
        if "roofline_memory_scope" in kernel.attributes:
            raise NotImplementedError("explicit grouped projection cache scope requires a GPU source and directional L2 bounds")
        with _fp8_source_work(kernel, hardware):
            traffic, active = _fp8_block_traffic(kernel)
            _, _, k, n = _projection(kernel)
            rows = sum(_fp8_block_counts(kernel)[0])
        compulsory = traffic.compulsory_bytes
        if _is_sglang_fp8_block_launch(kernel) and _sglang_fp8_block_uses_tma(kernel):
            # TMA moves a complete FP8 A box. Scales and stores already
            # have the valid-route mask, so only A has padding to remove.
            compulsory -= (active * _tile(kernel)[0] - rows) * k
        scale = 3 * rows * n * (k // _FP8_BLOCK_SIZE)
        operations = _fp8_block_operations(kernel, 2 * rows * k * n, scale, rows, n)
        demand = build_forward_demand(0, 0, False, operations)
        return prediction_from_ns(roofline_ns(demand, hardware, compulsory,
                                              tensor_role="compute_tensor_fp8"), "operator_roofline")

    def _source_resource_input(self, kernel: KernelSpec, hardware):
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import has_fused_moe_source, fused_moe_source_work
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe_fp8 import has_fp8_fused_moe_source
        from astermind.engine.compute.uni3sim.src.kernel.memory_routed_moe import has_routed_moe_source, routed_moe_source_demands
        if has_routed_moe_source(kernel,hardware):
            from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import fused_moe_memory_access_program
            work = routed_moe_source_demands(fused_moe_memory_access_program(kernel,hardware),expected_kernel=kernel,expected_hardware=hardware)
            with fused_moe_source_work(kernel,work):
                return self._resource_input(kernel,hardware)
        if has_fp8_fused_moe_source(kernel):
            with _fp8_source_work(kernel, hardware):
                return self._resource_input(kernel,hardware)
        if has_fused_moe_source(kernel, hardware):
            return self._grouped_input(kernel, hardware, issued_only=False)
        return self._resource_input(kernel,hardware)

    def _resource_input(self, kernel: KernelSpec, hardware):
        # One evaluator case first materializes this analytical input for its
        # Formula-Ceiling observation, then immediately invokes Forward and
        # Roofline for the exact same immutable KernelSpec.  The source-derived
        # L2 replay and grouped-matmul envelope are independent of the method,
        # so retain just that one current-object construction.  Return fresh
        # outer mappings so callers cannot mutate the retained input; object
        # identity keeps the cache strictly within the currently evaluated
        # spec rather than becoming a shape/result lookup table.
        if (self._cached_resource_kernel is kernel
                and self._cached_resource_hardware is hardware):
            if self._cached_resource_value is None:
                raise RuntimeError("FusedMoE resource-input cache is incomplete")
            cached_input, cached_compulsory = self._cached_resource_value
            return dataclasses.replace(
                cached_input,
                demand_per_resource=dict(cached_input.demand_per_resource),
                resource_time_overrides_ns=dict(
                    cached_input.resource_time_overrides_ns),
            ), cached_compulsory
        self._prepared_paths.clear()
        resource_input, compulsory = _model(kernel, hardware, prepared_paths=self._prepared_paths)
        self._cached_resource_kernel = kernel
        self._cached_resource_hardware = hardware
        self._cached_resource_value = (resource_input, compulsory)
        return resource_input, compulsory

    def roofline_without_launch(self, kernel: KernelSpec, hardware):
        if (kernel.variant == "routed_experts" and "mathematical_program" in kernel.attributes
                and kernel.attributes["mathematical_program"] == "flashinfer_0_6_18_sm90_cutlass_block_fp8_ep"):
            from astermind.engine.compute.uni3sim.src.kernel.predictors.fused_moe_cutlass_fp8 import predict_cutlass_ep
            return predict_cutlass_ep(kernel, hardware, method="operator_roofline")
        if kernel.variant == "routed_experts" and "mathematical_program" in kernel.attributes:
            if kernel.attributes["mathematical_program"] == "sglang_0_5_19_fp8_fused_shared_swiglu_v1":
                work = sglang0519_fp8_fused_shared_logical_work(kernel)
                bandwidth = float(hardware.resource_by_role("dram").capacity)
                fp8_capacity = float(hardware.resource_by_role("compute_tensor_fp8").capacity)
                times = {part["stage"]: (max(part["mathematical_fp8_flops"] / fp8_capacity,
                    part["logical_bytes"] / bandwidth) if part["mathematical_fp8_flops"] else
                    roofline_ns(part["demand"], hardware, part["logical_bytes"]) * 1e-9)
                    for part in work["stages"]}
                prediction = prediction_from_ns(sum(times.values()) * 1e9, "operator_roofline")
                return dataclasses.replace(prediction, t_per_group=times,
                    diagnostics=PredictionDiagnostics(compute_time_s={}, memory=(), memory_access_classes=(),
                        memory_arbitration=(), pipeline=None, critical_path=work["source_stage_order"],
                        support_level="partial", limitations=work["limitations"]))
            if kernel.attributes["mathematical_program"] == "dsv4_mxfp4_w4a16_swiglu_v1":
                work = dsv4_marlin_moe_source_work(kernel)
                if (HWSpec.source_contract_supported("aggregate_gpu_source_roofline", hardware.hardware_id)
                        and hardware.gpu_vector_memory_only):
                    # W4A16 retains its existing BF16 tensor peak, not the
                    # FP8 peak. Activation/dequant/reduction issue is omitted
                    # only by this explicit approximation; bytes are retained.
                    ns = sum(roofline_ns({role: amount if role == "compute_tensor" else 0
                        for role, amount in stage["demand"].items()}, hardware,
                        sum(stage["read_write_bytes"].values())) for stage in work["stages"])
                    return prediction_from_ns(ns, "operator_roofline")
                missing = sorted({role for stage in work["stages"] for role, amount in stage["demand"].items()
                    if amount > 0 and role not in hardware._role_map and role not in hardware.unpriced_vector_roles})
                if missing:
                    raise NotImplementedError(f"{hardware.hardware_id} W4A16 expert source Roofline requires {tuple(missing)}; typed dequantization/router-weight and native provider remain separate")
                return prediction_from_ns(sum(roofline_ns(stage["demand"], hardware,
                    sum(stage["read_write_bytes"].values())) for stage in work["stages"]), "operator_roofline")
            if kernel.attributes["mathematical_program"] == "kimi_ep_marlin_swiglu_v1":
                work = kimi_ep_marlin_logical_work(kernel)
                tensor_role = hardware.dense_tensor_role_for_dtype(kernel.dtype)
                return prediction_from_ns(sum(roofline_ns(part["demand"], hardware,
                    part["logical_bytes"], tensor_role=tensor_role) for part in work["stages"]), "operator_roofline")
            bf16 = kernel.attributes["mathematical_program"] in ("unquantized_bf16_swiglu_v1",
                "unquantized_bf16_grouped_swiglu_v1", "unquantized_bf16_legacy_grouped_swiglu_v1")
            work = unquantized_bf16_experts_logical_work(kernel) if bf16 else block_fp8_experts_logical_work(kernel)
            vector = VectorPredictor()
            seconds = 0.0
            for rows, columns in work["quantization_inputs"]:
                quant = _expert_quantization_spec(kernel, rows, columns)
                seconds += vector.roofline_without_launch(quant, hardware).t_total_s
            bandwidth = float(hardware.resource_by_role("dram").capacity)
            seconds += work["output_initialization_bytes"] / bandwidth
            role = hardware.dense_tensor_role_for_dtype("bf16") if bf16 else "compute_tensor_fp8"
            for stage in work["matrix_stages"]:
                seconds += max(stage["mathematical_tensor_flops" if bf16 else "mathematical_fp8_flops"]
                    / float(hardware.resource_by_role(role).capacity),
                    stage["logical_bytes"] / bandwidth)
            demand = {role: 0 for role in ("compute_tensor", "compute_vector", "compute_reduction", "compute_fma", "compute_sfu", "compute_alu")}
            activation = work["activation"]
            demand.update(activation["source_arithmetic"]["baseline_demand"])
            seconds += roofline_ns(demand, hardware, activation["logical_bytes"]) * 1e-9
            reduction = work["weighted_sum"]
            demand["compute_fma"] = reduction["multiply_flops"] + reduction["addition_flops"]
            demand["compute_sfu"] = 0
            seconds += roofline_ns(demand, hardware,
                reduction["logical_bytes"] + work["routing_id_payload_read_bytes"]) * 1e-9
            return prediction_from_ns(seconds * 1e9, "operator_roofline")
        if kernel.variant == "kimi_k3_marlin_experts":
            if (kernel.attributes["expert_parallel_size"] == 1 and not hardware.is_specification_projection
                    and hardware.supports_source_contract("marlin_routed_expert_source_launch_binding")):
                return _mxfp4_expert_boundary_roofline(kernel, hardware)
            work = kimi_k3_marlin_expert_roofline_work(kernel)
            return prediction_from_ns(sum(roofline_ns(stage["demand"], hardware,
                stage["logical_bytes"]) for stage in work["stages"]), "operator_roofline")
        return super().roofline_without_launch(kernel, hardware)

    def two_step(self, kernel: KernelSpec, hardware):
        if "modular_marlin_source" in kernel.attributes:
            return _marlin_source_prediction(kernel, hardware, "two_step")
        if (kernel.variant == "routed_experts" and kernel.attributes["expert_parallel_size"] == 1
                and (kernel.attributes["swiglu_limit"] is not None
                     or kernel.launch.algorithm == "vllm_marlin_moe_mxfp4_aggregate")):
            # The MXFP4 aggregate declares its own compiled W13/W2 tile,
            # block and stage grid; the clamp only selects the activation
            # arithmetic. Both are priced as the source submissions they are.
            return _marlin_source_prediction(kernel, hardware, "two_step")
        inp = _two_step_work(self.forward_resource_input, kernel, hardware,
                             separate_service=_separate_expert_service)
        return PerformanceFormula(hardware).predict_kernel(inp)

    def marlin_peak(self, kernel: KernelSpec, hardware):
        return _marlin_source_prediction(kernel, hardware, "impl_aware_roofline")

    def roofline_source_stages(self, kernel: KernelSpec, hardware):
        if "modular_marlin_source" in kernel.attributes:
            return _marlin_source_prediction(kernel, hardware, "operator_roofline")
        if kernel.launch is None and kernel.variant == "routed_experts":
            prediction = _prepared_ep_reference_prediction(kernel, hardware, "operator_roofline")
            if prediction is None:
                raise NotImplementedError("prepared BF16 expert source stages are unavailable")
            return prediction
        return _marlin_source_prediction(kernel, hardware, "operator_roofline")

    def operator_roofline(self, kernel: KernelSpec, hardware):
        if (kernel.variant == "routed_experts" and kernel.attributes["swiglu_limit"] is not None
                and kernel.attributes["expert_parallel_size"] == 1):
            if hardware.supports_source_contract("marlin_routed_expert_source_launch_binding"):
                return _mxfp4_expert_boundary_roofline(kernel, hardware)
            work = dsv4_marlin_moe_roofline_work(kernel, hardware)
            return prediction_from_ns(sum(roofline_ns(stage["demand"], hardware,
                sum(stage["read_write_bytes"].values())) for stage in work["stages"]), "operator_roofline")
        # The prepared projection has the same dimensions and histograms as
        # the logical tiles. Keep the public checks for uneven partitions and
        # devices without the prepared recipe, including masked rows.
        if (kernel.variant in ("w1", "w2") and kernel.attributes["expert_parallel_size"] == 2
                and len(kernel.attributes["owned_experts"]) * 2 == kernel.shape["experts"]
                and hardware.supports_source_contract("vllm_unquantized_prepared_expert_source_recipe")):
            inp, compulsory = self.forward_resource_input(kernel, hardware)
        else:
            inp, compulsory = self.resource_input(kernel, hardware)
        demand = inp.demand_per_resource
        from astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe import has_fused_moe_source
        source_projection = has_fused_moe_source(kernel, hardware) and not _is_fp8_block_launch(kernel)
        cache_scope_supported = (source_projection and hardware.kernel_memory_model == "gpu_mshr"
                                and hardware.memory_subsystem["roofline_l2_read_peak_bytes_per_s"] is not None)
        if "roofline_memory_scope" in kernel.attributes and not cache_scope_supported:
            raise NotImplementedError("explicit grouped projection cache scope requires a GPU source and directional L2 bounds")
        if source_projection:
            # Physical Triton/CANN tensor tiles include zero-padded routes.
            # The mathematical baseline contracts only the actual expert rows.
            _, _, k, n = _projection(kernel)
            global_counts, local_counts = _routing(kernel)
            local_rows = sum(local_counts)
            demand = {**demand, "compute_tensor": 2 * local_rows * k * n}
            if cache_scope_supported:
                output_rows = _gpu_projection_output_rows(kernel, sum(global_counts), local_rows)
                writes = output_rows * n * kernel.shape["dtype_bytes"]
                return gpu_cache_scope_roofline(kernel, hardware, demand, compulsory - writes, writes)
            if hardware.kernel_memory_model == "npu_tile":
                # Compulsory source operands, distinct from the CANN Forward
                # traversal's downstream weight and activation replay.
                work = _cann_grouped_matmul_work(kernel)
                compulsory = _cann_grouped_matmul_traffic(kernel, work).dram_total_bytes
        return prediction_from_ns(roofline_ns(demand, hardware, compulsory), "operator_roofline")

    def pipeweave(self, kernel: KernelSpec, hardware, *, model_hardware=None):
        if kernel.variant == "routed_experts" and kernel.attributes["swiglu_limit"] is not None:
            raise NotImplementedError("clamped routed experts supports Roofline only")
        if kernel.attributes["expert_parallel_size"] != 1:
            raise NotImplementedError(
                "PipeWeave FUSED_MOE does not model rank-local expert "
                "parallel execution")
        from astermind.engine.compute.uni3sim.src.kernel.predictors.pipeweave_adapter import predict_fused_moe
        return predict_fused_moe(
            kernel, hardware, model_hardware=model_hardware)




ROUTING_ORDER_SENSITIVE_RECIPE_VARIANTS = frozenset((
    # This kernel walks the routing histogram as a cumulative prefix stream and
    # resolves a sorted position back to the expert index that produced it, so
    # it reads the axis in a finer way than the grouped projections do and the
    # relabelling below is not established for it.
    "moe_compute_expert_tokens",
))


def _expert_axis_class(counts, owned_experts):
    """Decompose one routing histogram into its physical class.

    The grouped projection turns each populated expert of this rank's shard
    into M tiles, in launch order; every other term the predictor derives from
    the axis is a sum over the whole axis or over its populated entries.  The
    class is therefore the shard's populated counts in launch order, how many
    of its experts stayed empty, and the multiset of the counts outside it.
    """

    if not owned_experts:
        return (0, -1, (), 0, tuple(sorted((count for count in counts if count), reverse=True)),
            sum(count == 0 for count in counts))
    shard_first = owned_experts[0]
    shard_last = owned_experts[-1]
    if shard_last - shard_first != len(owned_experts) - 1:
        raise ValueError(
            "FUSED_MOE expert shard must be a contiguous expert range")
    shard_populated = []
    shard_empty = 0
    other_populated = []
    other_empty = 0
    for expert, count in enumerate(counts):
        if shard_first <= expert <= shard_last:
            if count:
                shard_populated.append(count)
            else:
                shard_empty += 1
        elif count:
            other_populated.append(count)
        else:
            other_empty += 1
    other_populated.sort(reverse=True)
    return (
        shard_first,
        shard_last,
        tuple(shard_populated),
        shard_empty,
        tuple(other_populated),
        other_empty,
    )


def canonical_expert_axis(tokens_per_expert, owned_experts):
    """Return the canonical routing of this histogram's physical class.

    The canonical member keeps each populated shard expert's rows in launch
    order and moves the shard's empty experts behind them, and orders the
    counts outside the shard by size.  The relabelling never crosses the shard
    boundary, so the contiguous expert placement, the local-equals-global mask
    inside the shard, and ``tokens * topk`` conservation all survive.
    """

    counts = tuple(tokens_per_expert)
    owned = tuple(owned_experts)
    (
        shard_first, shard_last, shard_populated, shard_empty,
        other_populated, other_empty,
    ) = _expert_axis_class(counts, owned)
    shard_values = iter(shard_populated + (0,) * shard_empty)
    other_values = iter(other_populated + (0,) * other_empty)
    canonical = tuple(
        next(shard_values) if shard_first <= expert <= shard_last
        else next(other_values)
        for expert in range(len(counts))
    )
    canonical_local = tuple(
        count if shard_first <= expert <= shard_last else 0
        for expert, count in enumerate(canonical)
    )
    return canonical, canonical_local


def prediction_equivalence_attributes(kernel: KernelSpec):
    """Name the physical routing class of one grouped-MoE launch.

    Every term this predictor derives from the routing histogram is one of
    three things: a sum over the whole expert axis, a sum over the populated
    experts, or the ordered sequence of populated local experts that the
    grouped launch turns into M tiles.  An expert index itself never enters a
    byte count, a tile count, or a service: it reaches the replay only as the
    label that separates one expert's weight objects from another's.

    The class therefore replaces the three expert-indexed contract fields.
    The shard is the contiguous placement of ``expert_rank`` inside
    ``expert_parallel_size`` and ``experts``, all of which the surrounding
    contract still carries, so the class plus that contract names exactly one
    physical routing up to the relabelling the hardware cannot observe.

    Returns ``None`` when the launch carries a per-expert payload that this
    relabelling would not carry with it.
    """

    if kernel.kind is not KernelType.FUSED_MOE or kernel.launch is None:
        return None
    attributes = kernel.attributes
    if attributes["expert_weight_tile_rows"] is not None:
        # A per-expert residency window is indexed by expert, so the class
        # would have to carry it through the same relabelling.  No launch
        # reaching this path declares one; keep the exact contract instead.
        return None
    equivalence = {
        name: value for name, value in attributes.items()
        if name not in (
            "tokens_per_expert", "local_tokens_per_expert", "owned_experts")
    }
    equivalence["expert_axis_class"] = _expert_axis_class(
        tuple(attributes["tokens_per_expert"]),
        tuple(attributes["owned_experts"]),
    )
    return equivalence


class _RoutedHardwareData:
    """Retain every native HW data edge, including nested configuration data."""

    def __init__(self, hardware):
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import Resource, ResourceGroup
        from astermind.engine.compute.uni3sim.src.kernel.model_contract import MemoryAccessClassSignature
        allowed = (HWSpec, Resource, ResourceGroup, MemoryAccessClassService,
            MemoryAccessClassSignature)
        self.rows, self.records, self.supported = [], [], True
        seen, pending = set(), [hardware]
        while pending:
            value = pending.pop()
            kind = type(value)
            if kind in (str, int, float, bool, bytes, type(None)):
                continue
            if id(value) in seen:
                continue
            seen.add(id(value))
            if kind is dict:
                keys, values = tuple(value), tuple(value.values())
                self.rows.append((value, kind, keys, values))
                pending.extend(keys)
                pending.extend(values)
            elif kind is list:
                self.rows.append((value, kind, (), tuple(value)))
                pending.extend(value)
            elif kind is tuple:
                pending.extend(value)
            elif kind in allowed:
                state = vars(value)
                self.records.append((value, kind, state))
                pending.append(state)
            else:
                self.supported = False
                break

    def unchanged(self):
        if not self.supported:
            return False
        for value, kind, state in self.records:
            if type(value) is not kind or vars(value) is not state:
                return False
        for value, kind, keys, values in self.rows:
            if type(value) is not kind or len(value) != len(values):
                return False
            if kind is dict:
                if (any(actual is not old for actual, old in zip(value, keys))
                        or any(actual is not old for actual, old in zip(value.values(), values))):
                    return False
            elif any(actual is not old for actual, old in zip(value, values)):
                return False
        return True


def _routed_source_constant(value, active=()):
    """Snapshot native mutable source constants/defaults without object repr."""
    from enum import Enum
    from types import MappingProxyType
    kind = type(value)
    if kind in (str, int, bool, bytes, type(None)):
        return kind, value
    if kind is float:
        return kind, value.hex()
    if value is Ellipsis or value is dataclasses.MISSING or value is dataclasses._HAS_DEFAULT_FACTORY:
        # Generated dataclass constructors use these only as identity tokens.
        return kind, id(value)
    if isinstance(value, type):
        return type, value
    if any(value is parent for parent in active):
        raise TypeError("cyclic routed source dependency")
    active = (*active, value)
    if isinstance(value, Enum):
        return kind, _routed_source_constant(vars(value), active)
    if kind in (dict, MappingProxyType):
        return kind, tuple((_routed_source_constant(key, active), _routed_source_constant(item, active))
            for key, item in value.items())
    if kind in (tuple, list):
        return kind, tuple(_routed_source_constant(item, active) for item in value)
    if kind in (set, frozenset):
        return kind, frozenset(_routed_source_constant(item, active) for item in value)
    raise TypeError("unsupported mutable routed source dependency")


class _RoutedPublicSource:
    """Canonical Python bindings, functions and descriptor layouts for reuse.

    A changed source disables this optimization, rather than granting the new
    implementation the old expert-axis equivalence proof.
    """

    def __init__(self):
        from importlib import import_module
        from functools import cached_property
        from types import FunctionType
        self.modules = tuple(import_module(name) for name in (
            __name__, "astermind.engine.compute.uni3sim.src.kernel.predictors.common", "astermind.engine.compute.uni3sim.src.kernel.hardware_spec",
            "astermind.engine.compute.uni3sim.src.kernel.kernel_spec", "astermind.engine.compute.uni3sim.src.kernel.model_contract",
            "astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_config", "astermind.engine.compute.uni3sim.src.kernel.launch_config.tiling_spec",
            "astermind.engine.compute.uni3sim.src.kernel.launch_config.fused_moe_tiling",
            "astermind.engine.compute.uni3sim.src.kernel.memory_access", "astermind.engine.compute.uni3sim.src.kernel.memory_access_builder",
            "astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe", "astermind.engine.compute.uni3sim.src.kernel.memory_routed_moe",
            "astermind.engine.compute.uni3sim.src.kernel.memory_fused_moe_naive",
            "astermind.engine.compute.uni3sim.src.kernel.memory_moe_alignment", "astermind.engine.compute.uni3sim.src.kernel.memory_path_solver")) + fused_moe_output_relayout_sources()
        self.namespaces = ()
        self.classes, self.functions = [], []
        classes, functions = set(), set()
        for module in self.modules:
            for value in vars(module).values():
                if isinstance(value, type):
                    classes.update(value.__mro__)
                elif type(value) is FunctionType:
                    functions.add(value)
        for cls in classes:
            self.classes.append((cls, cls.__mro__, self._class_members(cls)))
            for member in vars(cls).values():
                if isinstance(member, (classmethod, staticmethod)):
                    member = member.__func__
                elif isinstance(member, property):
                    functions.update(f for f in (member.fget, member.fset, member.fdel)
                        if type(f) is FunctionType)
                elif isinstance(member, cached_property):
                    member = member.func
                if type(member) is FunctionType:
                    functions.add(member)
        pending = list(functions)
        while pending:
            function = pending.pop()
            if "__wrapped__" in vars(function):
                wrapped = vars(function)["__wrapped__"]
                if type(wrapped) is FunctionType and wrapped not in functions:
                    functions.add(wrapped)
                    pending.append(wrapped)
        self.functions = tuple((function, function.__code__, function.__defaults__,
            None if function.__kwdefaults__ is None else dict(function.__kwdefaults__))
            for function in functions)
        self.defaults, self.unsupported_defaults = [], []
        for function in functions:
            # Imported ABC methods (for example MutableMapping.pop) are not
            # called by the routed builder; their opaque stdlib sentinels do
            # not become dependencies of this source-specific reuse proof.
            if not function.__module__.startswith("astermind.engine.compute.uni3sim.src.kernel."):
                continue
            try:
                snapshot = _routed_source_constant((function.__defaults__, function.__kwdefaults__))
            except TypeError:
                self.unsupported_defaults.append(function.__qualname__)
            else:
                self.defaults.append((function, snapshot))
        # Mutable semantic reads in this exact routed source path. Other
        # fused/common pipeline tables are outside the admitted branch. These
        # dtype, identity and service-schema tables affect constructors and
        # validation even when no final traffic quantity reads them directly.
        from astermind.engine.compute.uni3sim.src.kernel import hardware_spec, kernel_spec, memory_access, model_contract
        self.constants = tuple((module, name, _routed_source_constant(vars(module)[name]))
            for module, names in ((hardware_spec, ("_SOURCE_CONTRACT_HARDWARE",)),
                (kernel_spec, ("DTYPE_BYTES",)),
                (memory_access, ("_SOURCE_IDENTITY_FIELDS",)),
                (model_contract, ("TYPED_COMPUTE_SERVICES_BY_ROLE", "_TYPED_COMPUTE_SERVICES",
                    "COMPUTE_EXACT_REQUEST_SERVICES_BY_ROLE", "_COMPUTE_EXACT_REQUEST_SERVICES",
                    "MEMORY_EXACT_REQUEST_SERVICES_BY_ROLE"))) for name in names)

    @staticmethod
    def _class_members(cls):
        members = dict(vars(cls))
        if "__slotnames__" in members:
            if type(members["__slotnames__"]) is not list or members["__slotnames__"]:
                return None
            del members["__slotnames__"]
        return members

    def seal(self):
        self.namespaces = tuple((module, self._namespace(module)) for module in self.modules)

    @staticmethod
    def _namespace(module):
        # These tokens memoize the source inspection itself. Their issuer's
        # function and every inspected namespace remain guarded separately.
        ignored = ("_default_source_epoch", "_default_source_rule", "_source_binding_epoch",
            "_source_recipe_signature", "_source_recipe_epoch")
        return {name: value for name, value in vars(module).items()
            if module.__name__ != "astermind.engine.compute.uni3sim.src.kernel.memory_access_builder" or name not in ignored}

    def unchanged(self):
        if self.unsupported_defaults:
            return False
        try:
            data_unchanged = (all(_routed_source_constant((function.__defaults__,
                    function.__kwdefaults__)) == snapshot for function, snapshot in self.defaults)
                and all(name in vars(module) and _routed_source_constant(vars(module)[name]) == snapshot
                    for module, name, snapshot in self.constants))
        except TypeError:
            return False
        return (data_unchanged and all(len(self._namespace(module)) == len(old)
                and all(name in vars(module) and vars(module)[name] is value
                    for name, value in old.items()) for module, old in self.namespaces)
            and all(cls.__mro__ == mro and self._class_members(cls) == members
                for cls, mro, members in self.classes)
            and all(function.__code__ is code and function.__defaults__ is defaults
                and function.__kwdefaults__ == keywords
                for function, code, defaults, keywords in self.functions))


def _routed_public_contract(value):
    """Only canonical recursively immutable specs receive value keys."""
    from types import MappingProxyType
    from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig, TilingSpec
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import L2ExecutionContext
    kind = type(value)
    if kind in (str, int, bool, bytes, type(None)):
        return kind, value
    if kind is float and math.isfinite(value):
        return kind, value.hex()
    if kind is KernelType:
        return kind, value.value
    if kind is tuple:
        return kind, tuple(_routed_public_contract(item) for item in value)
    if kind is MappingProxyType:
        return kind, tuple((_routed_public_contract(key), _routed_public_contract(item))
            for key, item in value.items())
    if kind in (KernelSpec, LaunchConfig, TilingSpec, L2ExecutionContext):
        if not kind.__dataclass_params__.frozen:
            raise TypeError("mutable routed resource contract")
        return kind, tuple((field.name, _routed_public_contract(getattr(value, field.name)))
            for field in dataclasses.fields(value))
    raise TypeError("noncanonical routed resource contract")


def _routed_public_resource_input(predictor, kernel, hardware):
    from contextvars import copy_context
    from types import MappingProxyType
    from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import _RUNTIME_CACHES
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import _PREDICTION_MEMORY_BINDINGS
    context = copy_context()
    eligible = (_RUNTIME_CACHES in context and context[_RUNTIME_CACHES] is not None
        and _PREDICTION_MEMORY_BINDINGS not in context
        and type(predictor) is FusedMoEPredictor and type(kernel) is KernelSpec
        and set(vars(predictor)) == {"_cached_resource_kernel", "_cached_resource_hardware",
            "_cached_resource_value", "_prepared_paths"}
        and type(hardware) is HWSpec and kernel.hardware_id == hardware.hardware_id
        and hardware.supports_source_contract("vllm_0_30_marlin_w4a16_ep1_public_resource_reuse")
        and hardware.kernel_memory_model == "gpu_mshr"
        and kernel.kind is KernelType.FUSED_MOE and kernel.variant == "routed_experts"
        and kernel.execution_support == "supported" and kernel.dtype == "bf16"
        and kernel.launch is not None and kernel.launch.algorithm == "vllm_marlin_moe_w4a16_aggregate"
        and kernel.attributes["expert_parallel_size"] == 1
        and kernel.attributes["routed_weight_dtype"] == "int4"
        and kernel.attributes["weight_group_size"] == 32
        and kernel.attributes["swiglu_limit"] is None
        and kernel.attributes["expert_weight_tile_rows"] is None
        and "mathematical_program" not in kernel.attributes)
    if not eligible:
        # In particular a mutated HW object can leave the admitted memory
        # model/identity domain. Never let the older one-object cache mask
        # the current constructor's rejection or newly supported behavior.
        if (predictor._cached_resource_kernel is kernel
                and predictor._cached_resource_hardware is hardware
                and type(kernel) is KernelSpec and kernel.variant == "routed_experts"
                and _RUNTIME_CACHES in context and context[_RUNTIME_CACHES] is not None
                and _PREDICTION_MEMORY_BINDINGS not in context):
            predictor._cached_resource_kernel = None
            predictor._cached_resource_hardware = None
            predictor._cached_resource_value = None
        return predictor._source_resource_input(kernel, hardware)
    if not _ROUTED_PUBLIC_SOURCE.unchanged():
        _ROUTED_PUBLIC_REUSE.clear()
        predictor._cached_resource_kernel = None
        predictor._cached_resource_hardware = None
        predictor._cached_resource_value = None
        return predictor._source_resource_input(kernel, hardware)
    try:
        # Prove the original as well as the substituted attributes: a mapping
        # proxy alone does not freeze a nested custom or mutable payload.
        _routed_public_contract(kernel)
        counts, local_counts = _routing(kernel)
        tile_m, _, _ = _tile(kernel)
        routed_rows = sum(local_counts)
        active_experts = sum(count > 0 for count in local_counts)
        padded_rows = sum(math.ceil(count / tile_m) * tile_m for count in local_counts if count > 0)
        if (counts != kernel.attributes["tokens_per_expert"]
                or local_counts != kernel.attributes["local_tokens_per_expert"] or counts != local_counts
                or any(type(count) is not int or count < 0 for count in counts)
                or type(kernel.attributes["expert_parallel_size"]) is not int
                or type(kernel.attributes["expert_rank"]) is not int or kernel.attributes["expert_rank"] != 0
                or kernel.attributes["owned_experts"] != tuple(range(kernel.shape["experts"]))
                or routed_rows != kernel.shape["tokens"] * kernel.shape["topk"] or active_experts == 0
                or tile_m not in (8, 16, 32, 48, 64) or kernel.launch.parameters["padded_rows"] != padded_rows):
            raise TypeError("unproven EP1 routed resource class")
        # This public-input class is deliberately separate from prediction
        # equivalence: retained traffic consumes rows, active weight operands
        # and padded M rows only. Source metadata/scratch and expert order do
        # not enter the returned tuple; all other spec/launch fields stay exact.
        attributes = {name: value for name, value in kernel.attributes.items()
            if name not in ("tokens_per_expert", "local_tokens_per_expert", "owned_experts")}
        fields = tuple((field.name, _routed_public_contract(
            (MappingProxyType(attributes), (routed_rows, active_experts, padded_rows)) if field.name == "attributes"
            else getattr(kernel, field.name))) for field in dataclasses.fields(kernel))
    except TypeError:
        predictor._cached_resource_kernel = None
        predictor._cached_resource_hardware = None
        predictor._cached_resource_value = None
        return predictor._source_resource_input(kernel, hardware)
    identity = id(hardware)
    if identity in _ROUTED_PUBLIC_REUSE:
        retained, guard, entries = _ROUTED_PUBLIC_REUSE[identity]
        if retained is not hardware:
            raise RuntimeError("routed public hardware identity collision")
        if not guard.unchanged():
            del _ROUTED_PUBLIC_REUSE[identity]
            predictor._cached_resource_kernel = None
            predictor._cached_resource_hardware = None
            predictor._cached_resource_value = None
        elif fields in entries:
            inp, compulsory = entries[fields]
            return dataclasses.replace(inp, demand_per_resource=dict(inp.demand_per_resource),
                resource_time_overrides_ns=dict(inp.resource_time_overrides_ns)), compulsory
    # The older one-object evaluator cache is not scoped to this experiment
    # and has no live HW proof. Every new run/class must construct its own
    # current input, even when the caller retained the same predictor object.
    predictor._cached_resource_kernel = None
    predictor._cached_resource_hardware = None
    predictor._cached_resource_value = None
    value = predictor._source_resource_input(kernel, hardware)
    if identity not in _ROUTED_PUBLIC_REUSE:
        guard = _RoutedHardwareData(hardware)
        if not guard.supported:
            return value
        if len(_ROUTED_PUBLIC_REUSE) >= 4:
            _ROUTED_PUBLIC_REUSE.popitem(last=False)
        entries = {}
        _ROUTED_PUBLIC_REUSE[identity] = hardware, guard, entries
    inp, compulsory = value
    if len(entries) >= 128:
        entries.clear()
    entries[fields] = dataclasses.replace(inp,
        demand_per_resource=dict(inp.demand_per_resource),
        resource_time_overrides_ns=dict(inp.resource_time_overrides_ns)), compulsory
    return value


_ROUTED_PUBLIC_REUSE = RuntimeCache()
_ROUTED_PUBLIC_SOURCE = _RoutedPublicSource()
_ROUTED_PUBLIC_SOURCE.seal()
