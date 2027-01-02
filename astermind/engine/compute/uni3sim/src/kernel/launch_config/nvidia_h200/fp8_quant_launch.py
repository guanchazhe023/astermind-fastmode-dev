"""Dynamic group-FP8 producer calls on H200.

fp8_utils.py selects CUDA for a contiguous input and Triton otherwise.
QuantFP8.forward_cuda's normal H200 oracle retains FP32 scale storage;its
packed choice is gated to SM100/120 in deep_gemm.py. The explicit packed
UE8M0 wrapper itself supports SM90. Packed non-contiguous inputs first
materialize via ATen Copy;scale packing/padding is in the quant kernel.
Only source geometry/layout/allocation facts are supplied,not service rates,
compiler register estimates,physical traffic or deployment identity.
"""

from astermind.engine.compute.uni3sim.src.kernel.launch_config import LaunchConfig
from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import group_quant_cuda_geometry
from astermind.engine.compute.uni3sim.src.kernel.launch_config.selection_primitives import ceil_div, require_dtype, require_shape


def select_vllm027_group_quant_launch(shape, stride):
    """0.27.1 fp8_utils.py, dynamic FlashInfer/DeepGEMM branch with E8M0 rounding.

    per_token_group_quant.cu selects the largest divisor of the actual
    group count, including for odd M. A non-contiguous BF16 matrix with
    unit final stride uses _per_token_group_quant_fp8_colmajor instead.
    """
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import (
        VLLM027_GROUP_CUDA, VLLM027_GROUP_TRITON, per_token_group_quant_geometry)
    rows, columns, elements = require_shape(shape, ("rows", "columns", "element_count"))
    if (rows < 32 or columns % 128 or rows * columns != elements
            or type(stride) is not int or stride < columns):
        raise ValueError("0.27.1 DeepGEMM requires M >= 32 and non-overlapping group128 rows")
    if stride == columns:
        blocks, threads = per_token_group_quant_geometry(elements)
        return LaunchConfig(VLLM027_GROUP_CUDA, (blocks, 1, 1), (threads, 1, 1),
            parameters={"dynamic_shared_bytes": threads // 16 * 128 * 2}, execution_variant="fp8_group_quant")
    return LaunchConfig(VLLM027_GROUP_TRITON, (elements // 128, 1, 1), (32, 1, 1),
        parameters={"input_row_stride": stride}, execution_variant="fp8_group_quant")


def select_deepgemm_input_quant_launch(shape):
    """Contiguous BF16 to e4m3 with FP32 DeepGEMM scales on SM90."""
    rows, columns = require_shape(shape, ("rows", "columns"))
    if columns % 128:
        raise ValueError("DeepGEMM group quantization requires complete groups per row")
    groups_per_row = columns // 128
    grid, threads, shared_bytes, groups_per_block = group_quant_cuda_geometry(rows, groups_per_row, 128, 2)
    # The compiled CUDA 12.9 census covers the full, sixteen-group CTA.
    full_template = groups_per_block == 16 and rows * groups_per_row % groups_per_block == 0
    if full_template:
        return LaunchConfig("vllm_per_token_group_quant_8bit", (grid, 1, 1), (threads, 1, 1),
            parameters={"source_bound_block_reduction": 1.0}, execution_variant="fp8_group_quant")
    # Static CUDA 12.1 SM90 reference compilation of vLLM 0.30
    # per_token_group_quant_8bit_kernel<c10::BFloat16,c10::Float8_e4m3fn,
    # true,UE8M0,float,CHECK_BOUNDS>, with Torch 2.13 headers (-O3, no
    # fast-math). Both UE8M0 specializations have the same register count.
    bounds = rows * groups_per_row % groups_per_block != 0
    return LaunchConfig("vllm_0_30_sm90_deepgemm_group128_cuda_reference", (grid, 1, 1), (threads, 1, 1),
        parameters={"dynamic_shared_bytes": float(shared_bytes), "registers_per_thread": 43.0 if bounds else 54.0},
        execution_variant="fp8_group_quant")


def select_deepgemm_scale_alignment_launch(rows, groups):
    """DeepGEMM e21c821f/e1f418c2 get_mn_major_tma_aligned_tensor on SM90, rank two."""
    if type(rows) is not int or type(groups) is not int or rows < 32 or groups < 1:
        raise ValueError("DeepGEMM dynamic wrapper scale alignment requires M >= 32 and full K128 groups")
    aligned = ceil_div(rows, 4) * 4
    if aligned == rows:
        return None
    if groups == 1:
        # The (rows,1) transposed scale is also contiguous. The source
        # checks its actual stride first, then runs its own transpose_fp32.
        return LaunchConfig("deepgemm_sm90_transpose_single_fp32_scale", (ceil_div(rows, 64), 1, 1),
            (512, 1, 1), execution_variant="gather", parameters={"dynamic_shared_bytes": 64.0 * 4})
    from dataclasses import replace
    from .torch_vector_launch import select_torch213_strided_copy_launch
    launch = select_torch213_strided_copy_launch({"element_count": rows * groups}, "fp32", {
        "tensor_iterator_source": "pytorch_2_13_sm90", "source_input_layout": "strided_nocast",
        "source_copy_flags": "same_nonnegated_real_dtype",
        "source_maximum_offset_bytes": 4 * ((groups - 1) * aligned + rows - 1)}, None)
    return replace(launch, execution_variant="gather")


def select_group_fp8_quant_recipe(shape, dtype, attributes, hardware):
    """Every submission for a selected2D group128 quantization producer.

    entry is quant_fp8_forward_cuda,per_token_group_quant_fp8,or the explicit
    per_token_group_quant_fp8_packed_for_deepgemm wrapper. Input row stride
    and resolved scale rounding are actual caller facts. out_q is fresh or
    an actual distinct contiguous same-shape FP8 tensor. No backend is
    inferred from duration and no missing oracle result receives a default.
    """
    if hardware.hardware_id != "nvidia_h200":
        raise ValueError("group FP8 producer source requires H200 HWSpec")
    require_dtype(dtype, ("bf16", "fp16", "fp32"))
    if (attributes["model_execution_version"] != "vllm_0_30_0"
            or attributes["source_component"] != "vllm_0_30_dynamic_group_fp8_quant"
            or attributes["source_input_layout"] != "row_major_unit_last_dim_aligned16"
            or attributes["source_output_q"] not in ("fresh_contiguous", "provided_distinct_contiguous_same_shape")
            or attributes["source_quant_output_dtype"] != "fp8_e4m3fn"):
        raise NotImplementedError("group FP8 quant requires its exact0.30 H2002D input and FP8 output source domain")
    columns, group, stride = require_shape(shape, ("columns", "group_size", "input_row_stride"))
    rows = shape["rows"]
    if type(rows) is not int or rows < 0:
        raise ValueError("group FP8 rows must be a non-negative integer")
    if group != 128 or columns % group or stride < columns:
        raise NotImplementedError("group FP8 producer binds non-overlapping2D rows with complete128-value groups")
    ue8m0 = attributes["source_scale_ue8m0"]
    if type(ue8m0) is not bool:
        raise TypeError("group FP8 source_scale_ue8m0 must be an actual resolved boolean")
    entry = attributes["source_entry"]
    packed = entry == "per_token_group_quant_fp8_packed_for_deepgemm"
    if entry == "quant_fp8_forward_cuda":
        # This is the dynamic group branch;static/per-token/per-tensor are
        # different operators. use_triton is not read by this source branch.
        if attributes["source_static_quant"] is not False or attributes["source_input_scale"] != "none":
            raise NotImplementedError("selected QuantFP8 source requires dynamic group quant withno input scale")
        if ue8m0:
            supported = attributes["source_use_deep_gemm_supported"]
            if type(supported) is not bool:
                raise TypeError("QuantFP8 requires its actual DeepGEMM support result")
            if supported:
                scale_format = attributes["source_deepgemm_scale_format"]
                if scale_format not in ("float32", "float32_ceil_ue8m0", "ue8m0"):
                    raise ValueError("QuantFP8 requires the actual DeepGEMM scale-format oracle result")
                if scale_format == "ue8m0":
                    raise NotImplementedError("normal H200 QuantFP8 oracle doesnot select SM100/120 packed storage;foreign cached-oracle scope is unbound")
    elif entry not in ("per_token_group_quant_fp8", "per_token_group_quant_fp8_packed_for_deepgemm"):
        raise NotImplementedError("group FP8 source entry is not bound")
    groups_per_row = columns // group
    if max(rows, columns, rows * groups_per_row) >= 2**31:
        raise NotImplementedError("group FP8 source counters must fit their signed-int host/kernel domain")
    contiguous = rows <= 1 or stride == columns
    width = 4 if dtype == "fp32" else 2
    if rows and width * ((rows - 1) * stride + columns - 1) >= 2**63:
        raise NotImplementedError("group FP8 source strided byte offsets exceed signed int64")
    if packed:
        require_dtype(dtype, ("bf16", "fp16"))
        if not ue8m0:
            raise ValueError("packed DeepGEMM source requires resolved UE8M0 scales")
        if rows == 0:
            raise NotImplementedError("packed wrapper hasno source zero-row guard before its zero-grid launch")
        prefix = ()
        if not contiguous:
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.nvidia_h200.torch_vector_launch import select_torch213_strided_copy_launch
            copy = select_torch213_strided_copy_launch({"element_count": rows * columns}, dtype, {
                "tensor_iterator_source": attributes["tensor_iterator_source"], "source_input_layout": "strided_nocast",
                "source_copy_flags": "same_nonnegated_real_dtype",
                "source_maximum_offset_bytes": width * ((rows - 1) * stride + columns - 1)}, hardware)
            prefix = (("input_contiguous_copy", copy),)
        packed_columns = ceil_div(groups_per_row, 4)
        aligned_rows = ceil_div(rows, 4) * 4
        padded_groups = packed_columns * 4
        kx = 16 if padded_groups % 16 == 0 else 8 if padded_groups % 8 == 0 else 4
        ry = 16 // kx
        grid = (ceil_div(aligned_rows, ry), padded_groups // kx, 1)
        if grid[0] >= 2**31 or grid[1] > 65535:
            raise NotImplementedError("packed FP8 source grid exceeds CUDA dimension bounds")
        # empty_strided([rows,packed_columns],[1,aligned_rows]) has a minimal
        # storage extent,not the whole aligned rectangle. The kernel's
        # num_scale_elems uses this exact extent for in-line padding guards.
        scale_elements = rows + (packed_columns - 1) * aligned_rows
        launch = LaunchConfig(f"vllm_0_30_sm90_group128_fp8_packed_{dtype}_kx{kx}_ry{ry}", grid, (128, 1, 1),
            parameters={"dynamic_shared_bytes": 0.0, "source_programmatic_stream_serialization": 1.0,
                "source_scale_row_stride": 1.0, "source_scale_column_stride": float(aligned_rows),
                "source_scale_allocation_bytes": float(scale_elements * 4),
                "source_packed_scale_columns": float(packed_columns), "source_output_q_rows": float(rows)})
        return (*prefix, ("group_fp8_quant_packed", launch))
    column_major, tma = attributes["source_column_major_scales"], attributes["source_tma_aligned_scales"]
    if type(column_major) is not bool or type(tma) is not bool:
        raise TypeError("group FP8 scale layout flags must be actual booleans")
    if rows == 0:
        return ()
    if column_major:
        scale_col_stride = ceil_div(rows, 4) * 4 if tma else rows
        scale_row_stride = 1
        scale_elements = rows + (groups_per_row - 1) * scale_col_stride
    else:
        scale_col_stride, scale_row_stride = 1, groups_per_row
        scale_elements = rows * groups_per_row
    params = {"source_scale_row_stride": float(scale_row_stride), "source_scale_column_stride": float(scale_col_stride),
        "source_scale_allocation_bytes": float(scale_elements * 4), "source_output_q_rows": float(rows)}
    scale = "ue8m0" if ue8m0 else "fp32"
    if contiguous:
        blocks, threads, shared, per_block = group_quant_cuda_geometry(rows, groups_per_row, group, width)
        # C++ ignores the wrapper's dummy layout flags;the actual output
        # strides choose COL_MAJOR,including the single-row degenerate case.
        col_template = scale_row_stride < scale_col_stride
        bounds = "bounds" if rows * groups_per_row % per_block else "full"
        params.update(dynamic_shared_bytes=float(shared), source_programmatic_stream_serialization=1.0)
        launch = LaunchConfig(f"vllm_0_30_sm90_group128_fp8_cuda_{dtype}_{scale}_col{int(col_template)}_g{per_block}_{bounds}",
            (blocks, 1, 1), (threads, 1, 1), parameters=params)
    else:
        # The fallback consumes real strided rows directly;it does not first
        # materialize input. group128 fixes BLOCK128,one warp andone stage.
        layout = "col" if column_major else "row"
        launch = LaunchConfig(f"vllm_0_30_sm90_group128_fp8_triton_{dtype}_{scale}_{layout}",
            (rows * groups_per_row, 1, 1), (32, 1, 1), parameters=params)
    return (("group_fp8_quant", launch),)
