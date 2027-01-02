"""Shared source operators for symbolic model forwards (no real tensors/GPU).

The initial profile is explicitly synchronous CUDA-source RMSNorm/RoPE with
in-place residual/RoPE and a source SiluAndMul output. It does not select an
actual provider, compiler, allocator or library workspace implementation.
"""

from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import runtime_lru_cache

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from math import isfinite, prod
from types import MappingProxyType

from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import KernelRequest, mhc_workspace_splits
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import (
    KernelType, PAGED_KV_CACHE_ATTRIBUTES, VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM,
    bf16_bmm_reference_span, glm_sm90_decode_threshold, linear_expert_partition,
    vllm_mnnvl_fused_allreduce_rmsnorm_payload_supported,
)
from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import BLOCK_FP8_WEIGHT_QUANTIZATION
from astermind.engine.compute.uni3sim.src.kernel.model_contract import CANN_ROTARY_MUL_HEAD_ATTRIBUTE
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import CollectiveConfig, SourceCollective
from .traced_forward import ForwardCollectiveGroup, ForwardTrace, ForwardWorkspace, _OperatorSite, _SourceAxis
from .step_operator_graph import OperatorType, OperatorNode
from .source_checks_native import _integer_elements
from .rope_dispatch import (CAT_SINGLE_INPUT_TENSOR_MOVE_NUMEL, ROPE_PROGRAM_ASCEND_NPUGRAPH_EX,
    ROPE_PROGRAM_ASCEND_QWEN_QKV, ROPE_PROGRAM_FUSED, ROPE_PROGRAM_METAX_INDUCTOR, ROPE_PROGRAM_NATIVE_COMPOSITE)
from .model_config import is_glm_fp8_attention_model_scope, is_deepseek_v4_parallel_model_scope


def _maca_native_copy_dispatch(tensor, runtime_source):
    """Derive existing Copy facts from a declared native owning allocation.

    Contiguity alone does not prove alignment. Offset aliases, including a
    two-byte BF16 slice, remain outside this deliberately owning-only scope.
    The output of the caller's Copy is a fresh native allocation.
    """
    from .runtime_inputs import MACA_COPY_RUNTIME_SOURCE
    if runtime_source != MACA_COPY_RUNTIME_SOURCE:
        raise ValueError("unknown MACA native Copy runtime source")
    if (not tensor.is_contiguous or tensor.view.offset_bytes != 0
            or tensor.view.view_id != tensor.view.allocation_id):
        raise NotImplementedError("MACA native Copy requires a contiguous owning input at offset zero")
    return {"disable_unroll_float_opt": False,
            "input_alignment_bytes": 4, "output_alignment_bytes": 4}


@runtime_lru_cache(maxsize=2048)
def _node_geometry_template(kind, pool, items, dtype, variant, rank):
    # Only native immutable key values reach this cache. The constructor owns
    # all validation; failed constructions never populate a proof template.
    return OperatorNode("geometry-template", kind, pool, dict(items), dtype, variant, rank, {})


def _node_geometry_validator_unchanged():
    node_type, namespace, methods, globals_owner, globals_snapshot = _NODE_GEOMETRY_VALIDATION
    return (OperatorNode is node_type and vars(node_type) == namespace
        and globals_owner == globals_snapshot
        and all(function.__code__ is code and function.__defaults__ == defaults
            and function.__kwdefaults__ == kwdefaults
            for function, code, defaults, kwdefaults in methods))


class SymbolicOperator:
    def __init__(self, trace, name, pool_name):
        self.trace, self.name, self.pool_name = trace, name, pool_name

    def node(self, kind, shape, dtype, variant, attributes=None):
        identity = self.trace.unique_name(self.name)
        annotations = {} if attributes is None else dict(attributes)
        if self.trace._sequence_ports is not None and (
                any(type(value) is _SourceAxis for value in shape.values()) or
                any(type(value) is _SourceAxis for value in annotations.values())):
            return _OperatorSite(identity, kind, self.pool_name, MappingProxyType(dict(shape)),
                dtype, variant, self.trace.rank, MappingProxyType(annotations))
        if type(shape) in (dict, MappingProxyType):
            items = tuple(shape.items())
            if (type(kind) is OperatorType and type(self.pool_name) is str
                    and type(dtype) in (str, type(None)) and type(variant) in (str, type(None))
                    and type(self.trace.rank) in (int, type(None))
                    and all(type(key) is str and type(value) is int for key, value in items)
                    and _node_geometry_validator_unchanged()):
                template = _node_geometry_template(kind, self.pool_name, items, dtype, variant, self.trace.rank)
                return template.with_attributes(annotations, node_id=identity)
        return OperatorNode(identity, kind, self.pool_name, shape,
            dtype=dtype, variant=variant, rank=self.trace.rank, attributes=annotations)


_COMPILED_FFN_VIEWS = ContextVar("compiled_ffn_views", default=())
COMPILED_FFN_ROLES = ("gate-up", "down")
# The uncaptured TP1 backbone emits the same extern_kernels.mm(..., out=) call
# for its attention projections (generated Inductor pieces of the formal run).
COMPILED_DENSE_PROJECTION_ROLES = ("qkv", "o-proj", "gate-up", "down")


@contextmanager
def compiled_ffn_views(roles=COMPILED_FFN_ROLES):
    """Retain operand views for the declared Torch/cuBLAS compiled dense forward."""
    if roles not in (COMPILED_FFN_ROLES, COMPILED_DENSE_PROJECTION_ROLES):
        raise ValueError("compiled mm.out views require a declared projection role set")
    token = _COMPILED_FFN_VIEWS.set(roles)
    try:
        yield
    finally:
        _COMPILED_FFN_VIEWS.reset(token)


class SymbolicLinear(SymbolicOperator):
    """Unquantized rank-local linear; optional FP32 C retains BF16 A/B."""
    def __init__(self, trace, name, pool_name, in_features, out_features, *, bias=False,
                 kind=OperatorType.LINEAR, output_dtype=None, vllm030_gate_linear=False,
                 ascend_nd2nz_views=False):
        super().__init__(trace, name, pool_name)
        if output_dtype not in (None, "bf16", "fp32"):
            raise NotImplementedError("symbolic linear output must be BF16 or FP32")
        self.in_features, self.out_features, self.bias, self.kind = in_features, out_features, bias, kind
        if (type(vllm030_gate_linear) is not bool or vllm030_gate_linear and (
                kind is not OperatorType.ROUTER or bias or output_dtype != "fp32")):
            raise ValueError("vLLM GateLinear source requires an unbiased FP32-output router")
        self.ascend_nd2nz_views = ascend_nd2nz_views
        self.vllm030_gate_linear = vllm030_gate_linear
        self.output_dtype = output_dtype

    def __call__(self, x):
        if x.shape[-1] != self.in_features:
            raise ValueError("symbolic linear input width disagrees with its constructor")
        dtype = x.dtype if self.output_dtype is None else self.output_dtype
        if dtype != x.dtype and (x.dtype != "bf16" or dtype != "fp32" or self.bias):
            raise NotImplementedError("mixed symbolic linear requires BF16 inputs, FP32 output and no bias")
        rows = prod(x.shape[:-1])
        # Keep the existing GEMM workload's matrix/vector descriptor. This
        # selects a discrete observation key, not a different source formula.
        variant = "gemv" if self.kind is OperatorType.LM_HEAD and rows == 1 else "gemm"
        layout = ({"a_layout": "row_major", "b_layout": "row_major", "c_layout": "row_major",
            "trans_a": False, "trans_b": True, "epilogue": "bias" if self.bias else "none"}
            if x.is_contiguous else {})
        node = self.node(self.kind, {"b": 1, "m": rows,
            "n": self.out_features, "k": self.in_features}, x.dtype, variant,
            {**({"gate_linear_source": "vllm_0_30_cuda_cutedsl"} if self.vllm030_gate_linear else {}),
                "has_bias": self.bias, "weight_dtype": x.dtype, "weight_group_size": 0, **layout,
                **({"source_component": "symbolic_fp32_linear"} if x.dtype == "fp32" else {}),
                **({"output_dtype": dtype}
                if self.output_dtype is not None else {})})
        weight = self.trace.parameter_view(self.name + ":weight",
            (self.out_features, self.in_features), x.dtype)
        if (self.ascend_nd2nz_views and x.dtype == "bf16" and len(x.shape) == 2
                and x.view.offset_bytes == 0 and weight.offset_bytes == 0
                and tuple(x.view.strides_bytes) == (2 * self.in_features, 2)
                and tuple(weight.strides_bytes) == (2 * self.in_features, 2)):
            # Keep only the source leading dimension. The dynamic token extent
            # must not become part of the reusable Serving graph control key.
            node = node.with_attributes({**node.attributes,
                "source_nd2nz_packed_stride_elements": self.in_features})
        if (x.dtype == "bf16" and self.kind is OperatorType.LINEAR
                and self.name.rsplit(":", 1)[-1] in _COMPILED_FFN_VIEWS.get()
                and x.view.offset_bytes == weight.offset_bytes == 0
                and (tuple(x.shape), tuple(x.view.strides_bytes)) in (
                    ((rows, self.in_features), (2*self.in_features, 2)),
                    ((1, rows, self.in_features), (2*rows*self.in_features, 2*self.in_features, 2)))
                and tuple(weight.shape) == (self.out_features, self.in_features)
                and tuple(weight.strides_bytes) == (2*self.in_features, 2)):
            # These checks project the actual BLAS view. Token extent may vary
            # under recorded graph reuse, while its packed leading dimension stays fixed.
            node = node.with_attributes({**node.attributes, "source_compiled_mm_packed_k": self.in_features})
        if x.dtype == "fp16":
            # Publish the actual source views; a runtime label alone cannot
            # establish BLAS operand strides or alignment of an alias.
            node = node.with_attributes({**node.attributes,
                "source_gemm_input_shape": tuple(x.shape),
                "source_gemm_input_strides_bytes": tuple(x.view.strides_bytes),
                "source_gemm_input_offset_bytes": x.view.offset_bytes,
                "source_gemm_weight_shape": tuple(weight.shape),
                "source_gemm_weight_strides_bytes": tuple(weight.strides_bytes),
                "source_gemm_weight_offset_bytes": weight.offset_bytes})
        return self.trace.call(node, (x,), shape=(*x.shape[:-1], self.out_features),
            dtype=dtype, parameters=(weight,)), None


def bmm_operand_view(trace, view):
    """Preserve the source tensor's byte addressing and backing capacity."""
    return (*view.strides_bytes, view.offset_bytes, trace._allocations[view.allocation_id].size_bytes)


class SymbolicBatchedLinear(SymbolicOperator):
    """BF16 bmm with distinct rank-local weights per batch and optional out.

    The tiled reference preserves the source strides and parent extents.
    Input views requiring an unbound packing program keep their logical
    no-launch footprint. The source trace retains their underlying storage.
    """

    def __init__(self, trace, name, pool_name, batches, in_features, out_features, *, weight_view=None):
        super().__init__(trace, name, pool_name)
        if any(type(value) is not int or value <= 0 for value in (batches, in_features, out_features)):
            raise ValueError("symbolic batched linear dimensions must be positive integers")
        self.batches, self.in_features, self.out_features = batches, in_features, out_features
        # Logical [head,K,N] byte strides, offset and parent extent. An
        # ordinary independent batched weight is stored in head-major order.
        self.weight_view = ((2*in_features*out_features, 2*out_features, 2, 0,
            2*batches*in_features*out_features) if weight_view is None else weight_view)

    @classmethod
    def mla(cls, trace, name, pool_name, heads, model, *, key):
        # vLLM MLA and K3 MLA process_weights_after_loading split [out,in]
        # into head-local key/value projections of the joint BF16 parent.
        # This reference fixes row-major [out,in] following materialization;
        # an installed dequantizer's choice of B storage remains unobserved.
        latent, key_dim, val_dim = model.kv_lora_rank, model.qk_nope_head_dim, model.v_head_dim
        head_stride = (key_dim + val_dim) * latent * 2
        strides = ((head_stride, latent*2, 2, 0) if key else
            (head_stride, 2, latent*2, key_dim*latent*2))
        k, n = (key_dim, latent) if key else (latent, val_dim)
        return cls(trace, name, pool_name, heads, k, n, weight_view=(*strides, heads*head_stride))

    def __call__(self, x, *, out=None, controls=()):
        self.trace._check_tensor(x)
        if len(x.shape) != 3 or x.shape[0] != self.batches or x.shape[-1] != self.in_features or x.dtype != "bf16":
            raise ValueError("symbolic batched linear requires matching BF16 [batch,rows,in_features]")
        batches, rows, width = x.shape
        if out is not None:
            self.trace._check_tensor(out)
            if out.shape != (batches, rows, self.out_features) or out.dtype != x.dtype:
                raise ValueError("symbolic batched linear out must match its BF16 result")
            if out.view.allocation_id == x.view.allocation_id:
                raise NotImplementedError("symbolic batched linear requires independent input/output storage")
            if (not out.is_contiguous
                    and out.view.strides_bytes != (self.out_features * 2, batches * self.out_features * 2, 2)):
                raise NotImplementedError("symbolic batched linear out requires dense or token/head-interleaved storage")
        a = bmm_operand_view(self.trace, x.view)
        c = ((2*rows*self.out_features, 2*self.out_features, 2, 0, 2*batches*rows*self.out_features)
            if out is None else bmm_operand_view(self.trace, out.view))
        if type(rows) is _SourceAxis:
            # Token-major MLA inputs have an unbound outer row count. The
            # closed head/feature tile must fit one physical token stride.
            if a[2] != 2 or a[0] < 2 * width or a[1] < (batches - 1) * a[0] + 2 * width:
                raise ValueError("unbound MLA BMM requires disjoint token-major inputs")
            copy_input = False
        else:
            copy_input = bf16_bmm_reference_span(a[:3], x.shape) is None
        if copy_input:
            # Valid torch inputs can need ATen to copy/prepare a matrix.
            # The no-launch ABI counts its mathematical operand footprint.
            layout = {"a_batch_stride_elements": rows * width,
                "b_batch_stride_elements": width * self.out_features,
                "c_batch_stride_elements": rows * self.out_features}
        else:
            layout = {"bmm_operand_views": (a, self.weight_view, c), "a_batch_stride_elements": a[0] // 2,
                "b_batch_stride_elements": self.weight_view[0] // 2, "c_batch_stride_elements": c[0] // 2}
        node = self.node(OperatorType.LINEAR, {"b": batches, "m": rows,
            "n": self.out_features, "k": width}, "bf16", "batched_gemm", {
                "source_component": "symbolic_batched_linear",
                "batch_layout": "strided", **layout,
                "weight_dtype": "bf16", "weight_group_size": 0, "has_bias": False})
        return self.trace.call(node, (x,), shape=(batches, rows, self.out_features), dtype=x.dtype, out=out, controls=controls)


class SymbolicConcat(SymbolicOperator):
    """Last-axis concatenation into fresh or caller-provided strided storage."""

    def __call__(self, *inputs, out=None, mla_q_kernel=False, native_rotary=False, flashmla_source=None,
                 torch213_cat=False, controls=()):
        if len(inputs) < 2:
            raise ValueError("symbolic concat requires at least two tensors")
        for tensor in inputs:
            self.trace._check_tensor(tensor)
        first = inputs[0]
        if any(tensor.shape[:-1] != first.shape[:-1] or tensor.dtype != first.dtype for tensor in inputs):
            raise ValueError("symbolic concat requires equal leading axes and dtype")
        shape = (*first.shape[:-1], sum(tensor.shape[-1] for tensor in inputs))
        if out is not None:
            self.trace._check_tensor(out)
            if any(out.view.allocation_id == tensor.view.allocation_id for tensor in inputs):
                raise NotImplementedError("symbolic concat requires separate output backing")
        facts = {}
        if torch213_cat:
            if (torch213_cat is not True or flashmla_source is not None or mla_q_kernel or native_rotary
                    or out is not None or len(shape) != 2 or first.dtype != "bf16"):
                raise ValueError("Torch2.13 matrix cat requires BF16 inputs and a fresh result")
            # ATen Shape.cu uses copy_ per narrow output when 32-bit
            # element indexing fails on any input or the result.
            if (prod(shape) >= 2**31 - 1 or any(sum((n - 1) * s for n, s in
                    zip(x.shape, x.view.strides_bytes, strict=True)) >= 2 * (2**31 - 1) for x in inputs)):
                result = self.trace.tensor(self.name + ":result", shape, first.dtype)
                for i, (source, destination) in enumerate(zip(inputs,
                        result.split(tuple(x.shape[-1] for x in inputs)), strict=True)):
                    SymbolicCopy(self.trace, self.name + f":copy-{i}", self.pool_name)(
                        source, destination, torch213_copy=True, controls=controls)
                return result
            result = self.trace._dense_view(self.name, shape, first.dtype)
            facts.update(source_component="vllm_0_30_torch213_cat_bf16", source_model_execution_version="vllm_0_30_0",
                torch213_cat_views=tuple((*v.shape, *v.strides_bytes, v.offset_bytes)
                    for v in (*(x.view for x in inputs), result)))
        if flashmla_source is not None:
            # FlashMLA.forward_mqa calls torch.cat(q, dim=-1) on the BMM
            # result and the rotated slice. ForwardTrace.call owns the fresh
            # dense result. Neither input is repacked by the wrapper.
            if (flashmla_source != "vllm_0_30_flashmla_bf16" or mla_q_kernel or native_rotary
                    or out is not None or len(inputs) != 2 or len(shape) != 3 or first.dtype != "bf16"
                    or inputs[0].view.allocation_id == inputs[1].view.allocation_id):
                raise ValueError("FlashMLA torch.cat requires two separate BF16 inputs and a fresh result")
            result = self.trace._dense_view(self.name, shape, first.dtype)
            facts.update(source_component=flashmla_source, source_model_execution_version="vllm_0_30_0",
                torch213_mla_cat_views=tuple((*v.shape, *v.strides_bytes, v.offset_bytes)
                    for v in (inputs[0].view, inputs[1].view, result)))
        if native_rotary:
            if (out is not None or len(inputs) != 2 or inputs[0].shape != inputs[1].shape
                    or not all(tensor.is_contiguous for tensor in inputs)):
                raise ValueError("native rotary concat requires two contiguous equal-width halves")
            facts["source_concat_half_width"] = inputs[0].shape[-1]
        if mla_q_kernel:
            if (len(inputs) != 2 or out is None or len(shape) != 3
                    or tuple(x.shape[-1] for x in inputs) != (512, 64)
                    or out.shape != shape or out.dtype != first.dtype):
                raise ValueError("concat_mla_q requires the two source Q halves and its output arena")
            facts["mla_q_concat_separate_inputs"] = inputs[0].view.allocation_id != inputs[1].view.allocation_id
            facts["mla_q_concat_views"] = tuple(
                (*x.shape, *x.view.strides_bytes, x.view.offset_bytes) for x in (*inputs, out))
        node = self.node(OperatorType.GATHER, {"elements": prod(shape), "rows": prod(shape[:-1]),
            "hidden": shape[-1]}, first.dtype, "gather", {"gather_factor": 1, "index_count": 0,
                "index_bytes": 8, "scattered": False, "materialized_output": True,
                "source_operation": "cat_last_dim", **facts})
        return self.trace.call(node, inputs, shape=shape, dtype=first.dtype, out=out, controls=controls)


class SymbolicFloat32Cast(SymbolicOperator):
    """Aten BF16->FP32 materialization; FP32 inputs keep their backing."""

    def __call__(self, x, *, vllm011_router_topk=None):
        self.trace._check_tensor(x)
        if x.dtype == "fp32":
            return x
        if x.dtype != "bf16":
            raise NotImplementedError("symbolic float32 cast requires BF16 or FP32 input")
        attributes = {"operation": "cast_bf16_float32", "reads": 1, "writes": 1}
        if vllm011_router_topk is not None:
            if (len(x.shape) != 2 or type(vllm011_router_topk) is not int
                    or not 1 <= vllm011_router_topk <= x.shape[1]):
                raise ValueError("0.11 router cast requires its actual logits matrix and topk")
            attributes.update(source_component="vllm_0_11_symbolic_router_logits_cast",
                model_execution_version="vllm_0_11_0",
                source_moe_router_shape=(*x.shape, vllm011_router_topk),
                source_input_layout=("contiguous_aligned_16"
                    if x.is_contiguous and x.view.offset_bytes % 16 == 0 else "unbound"))
        node = self.node(OperatorType.ELEMENTWISE, {"elements": prod(x.shape)}, "bf16", "elementwise", attributes)
        return self.trace.call(node, (x,), shape=x.shape, dtype="fp32")


class SymbolicPositionZeroMask(SymbolicOperator):
    """Version-bound MTP position mask: indexed fill or fresh where output."""

    def __call__(self, positions, embeddings, *, position_values, model_execution_version="vllm_0_11_0"):
        if model_execution_version not in ("vllm_0_11_0", "vllm_0_27_1"):
            raise ValueError("MTP position mask requires its declared source version")
        rows, width = embeddings.shape
        if (positions.shape != (rows,) or positions.dtype != "int64" or embeddings.dtype != "bf16"
                or not isinstance(position_values, tuple) or len(position_values) != rows
                or any(type(p) is not int or p < 0 for p in position_values)):
            raise ValueError("MTP position mask requires explicit INT64 positions and BF16 embedding rows")
        fresh_where = model_execution_version == "vllm_0_27_1"
        attrs = {"source_component": "vllm_0_27_1_symbolic_mtp_position_where" if fresh_where else "symbolic_mtp_position_mask",
            "model_execution_version": model_execution_version,
            "masked_rows": position_values.count(0), "symbolic_workspace_complete": False}
        node = self.node(OperatorType.VECTOR, {"elements": rows * width, "rows": rows, "hidden": width},
            "int64", "vllm_mtp_position_mask", {**attrs, "stage": "compare"})
        mask = self.trace.call(node, (positions,), shape=(rows,), dtype="bool")
        node = self.node(OperatorType.VECTOR, {"elements": rows * width, "rows": rows, "hidden": width},
            "bf16", "vllm_mtp_position_mask", {**attrs, "stage": "where" if fresh_where else "fill"})
        if fresh_where:
            return self.trace.call(node, (mask, embeddings), shape=embeddings.shape, dtype=embeddings.dtype)
        return self.trace.call(node, (mask,), shape=embeddings.shape, dtype=embeddings.dtype, out=embeddings)


class SymbolicV32EHNorm(SymbolicOperator):
    """vLLM0.30 fused masked embedding/previous-hidden RMSNorm + concat.

    Persistent weights and all operands are metadata only. Position zero
    still reads its embedding row, as in the Triton source. No separate
    mask, norm or concatenation allocation/launch is invented.
    """

    @classmethod
    def declare(cls, name, pool_name, *dimensions):
        """Declare operand ports without allocating rank-local weights."""
        instance = cls.__new__(cls)
        instance._declare(name, pool_name, *dimensions)
        return instance

    def __init__(self, trace, name, pool_name, *dimensions, **options):
        self._declare(name, pool_name, *dimensions, **options)
        self.trace = trace
        self.bind_norm_weights()

    def _declare(self, name, pool_name, width, epsilon, *, legacy_dummy_retained_inputs=False,
                 sm90_source_geometry=False):
        super().__init__(None, name, pool_name)
        if (type(width) is not int or width <= 0 or type(epsilon) not in (int, float)
                or not isfinite(epsilon) or epsilon <= 0):
            raise ValueError("V32 fused EH requires positive width and finite source epsilon")
        self.width, self.epsilon = width, epsilon
        if type(legacy_dummy_retained_inputs) is not bool:
            raise TypeError("V32 EH retained-input source must be explicit")
        self.legacy_dummy_retained_inputs = legacy_dummy_retained_inputs
        if type(sm90_source_geometry) is not bool or (sm90_source_geometry and width != 6144):
            raise ValueError("SM90 EH norm geometry requires its qualified width")
        self.sm90_source_geometry = sm90_source_geometry

    def bind_norm_weights(self):
        self.enorm = self.trace.tensor(self.name + ":enorm.weight", (self.width,), "bf16", persistent=True)
        self.hnorm = self.trace.tensor(self.name + ":hnorm.weight", (self.width,), "bf16", persistent=True)

    def _positions(self, positions, previous_hidden, position_values):
        self.trace._check_tensor(positions)
        self.trace._check_tensor(previous_hidden)
        rows = positions.shape[0]
        if (positions.shape != (rows,) or positions.dtype != "int64"
                or previous_hidden.shape != (rows, self.width) or previous_hidden.dtype != "bf16"
                or previous_hidden.view.strides_bytes[-1] != 2
                or (not (self.trace._sequence_ports is not None and type(position_values) is _SourceAxis)
                    and (position_values is not None if self.legacy_dummy_retained_inputs else
                    not isinstance(position_values, tuple) or len(position_values) != rows
                    or any(type(p) is not int or p < 0 for p in position_values)))):
            raise ValueError("V32 fused EH requires INT64 positions, explicit values and BF16 hidden rows")
        return rows

    def _fused(self, inputs, rows, position_values, *, embedded):
        if self.sm90_source_geometry and any(not operand.is_contiguous or operand.view.offset_bytes % 16
                for operand in inputs):
            raise ValueError("SM90 EH norm geometry requires aligned contiguous operands")
        node = self.node(OperatorType.NORM, {"rows": rows, "hidden": self.width,
            "dtype_bytes": 2, "position_bytes": 8, **({"input_id_bytes": 4} if embedded else {})},
            "bf16", "dsv32_embed_eh_norm" if embedded else "dsv32_eh_norm", {
                "source_component": "vllm_0_30_symbolic_v32_eh_norm",
                "model_execution_version": "vllm_0_30_0", "epsilon": self.epsilon,
                "masked_rows": None if self.legacy_dummy_retained_inputs else (
                    _SourceAxis("masked:" + position_values.name) if type(position_values) is _SourceAxis else position_values.count(0)),
                **({"source_eh_norm_program": "vllm_0_30_triton_3_7_1_sm90_h6144"} if self.sm90_source_geometry else {}),
                **({"input_values_source": "legacy_dummy_retained_buffer"} if self.legacy_dummy_retained_inputs else {}),
                "symbolic_workspace_complete": False,
                "input_roles": (("positions", "input_ids", "embedding_table", "previous_hidden", "enorm_weight", "hnorm_weight")
                    if embedded else ("positions", "inputs_embeds", "previous_hidden", "enorm_weight", "hnorm_weight"))})
        return self.trace.call(node, inputs, shape=(rows, 2 * self.width), dtype="bf16")

    def __call__(self, positions, inputs_embeds, previous_hidden, *, position_values):
        rows = self._positions(positions, previous_hidden, position_values)
        self.trace._check_tensor(inputs_embeds)
        if (inputs_embeds.shape != previous_hidden.shape or inputs_embeds.dtype != "bf16"
                or inputs_embeds.view.strides_bytes[-1] != 2):
            raise ValueError("V32 fused EH requires matching BF16 embedding rows")
        return self._fused((positions, inputs_embeds, previous_hidden, self.enorm, self.hnorm),
            rows, position_values, embedded=False)


class SymbolicV4MTPInputNorm(SymbolicOperator):
    """Actual V4 fused masked embedding norm and four independent hidden norms.

    One source kernel returns two fresh tensors; it does not concatenate
    embedding and hidden, broadcast a norm, or normalize a flattened4H row.
    """

    def __init__(self, trace, name, pool, model):
        super().__init__(trace, name, pool)
        if model.model_type != "deepseek_v4" or model.hc_mult != 4 or model.compute_dtype != "bf16":
            raise NotImplementedError("V4 NextN input norm requires the original BF16 four-stream model")
        self.width, self.epsilon = model.hidden_size, model.target_semantics.rms_norm_eps
        self.enorm = trace.parameter_view(name + ":enorm.weight", (self.width,), "bf16")
        self.hnorm = trace.parameter_view(name + ":hnorm.weight", (self.width,), "bf16")

    def __call__(self, positions, embedding, previous_hidden, *, position_values):
        for value in (positions, embedding, previous_hidden):
            self.trace._check_tensor(value)
        rows = embedding.shape[0]
        if (embedding.shape != (rows, self.width) or previous_hidden.shape != (rows, 4, self.width)
                or embedding.dtype != "bf16" or previous_hidden.dtype != "bf16"
                or not embedding.is_contiguous or not previous_hidden.is_contiguous
                or positions.shape != (rows,) or positions.dtype != "int64"
                or type(position_values) is not tuple or len(position_values) != rows
                or any(type(value) is not int or value < 0 for value in position_values)):
            raise ValueError("V4 NextN requires explicit positions and contiguous BF16 embedding/four-stream hidden")
        node = self.node(OperatorType.NORM,
            {"rows": rows, "hidden": self.width, "hc_mult": 4, "dtype_bytes": 2, "position_bytes": 8},
            "bf16", "dsv4_mtp_input_norm", {
                "source_component": "vllm_0_30_v4_fused_mtp_input_rmsnorm",
                "epsilon": self.epsilon, "masked_embedding_rows": position_values.count(0),
                "source_grid": (rows, 5), "numerical_values_computed": False})
        return self.trace.call_outputs(node,
            (embedding, positions, previous_hidden), parameters=(self.enorm, self.hnorm), outputs=(
                ("embedding_norm", embedding.shape, "bf16"),
                ("hidden_norm", previous_hidden.shape, "bf16")))


class SymbolicV32EmbedEHNorm(SymbolicV32EHNorm):
    """TP1 full-vocabulary gather folded into the same EH source operation."""

    def __init__(self, trace, name, pool_name, *dimensions, **options):
        super().__init__(trace, name, pool_name, *dimensions, **options)
        self.bind_embedding_weight()

    def _declare(self, name, pool_name, width, vocab, epsilon, *, legacy_dummy_retained_inputs=False,
                 sm90_source_geometry=False):
        if type(vocab) is not int or vocab <= 0:
            raise ValueError("V32 fused embedding EH requires a positive full vocabulary")
        super()._declare(name, pool_name, width, epsilon, legacy_dummy_retained_inputs=legacy_dummy_retained_inputs,
            sm90_source_geometry=sm90_source_geometry)
        self.vocab = vocab

    def bind_embedding_weight(self):
        self.embedding_table = self.trace.tensor(self.name + ":embed_tokens.weight", (self.vocab, self.width),
            "bf16", persistent=True)

    def __call__(self, input_ids, positions, previous_hidden, *, position_values, input_token_ids):
        rows = self._positions(positions, previous_hidden, position_values)
        self.trace._check_tensor(input_ids)
        if (input_ids.shape != (rows,) or input_ids.dtype != "int32"
                or (input_token_ids is not None if self.legacy_dummy_retained_inputs else
                    not isinstance(input_token_ids, tuple) or len(input_token_ids) != rows
                    or any(type(token) is not int or not 0 <= token < self.vocab for token in input_token_ids))):
            raise ValueError("V32 fused embedding EH requires explicit in-vocabulary INT32 token IDs")
        return self._fused((positions, input_ids, self.embedding_table, previous_hidden, self.enorm, self.hnorm),
            rows, position_values, embedded=True)


class SymbolicBiasedSigmoidTopK(SymbolicOperator):
    """GLM4's single-group logical routing, with separate unbiased weights.

    This mathematical projection does not select fused CUDA or torch,
    compute expert IDs, or assert their finite-precision equivalence.
    """

    def __init__(self, trace, name, pool_name, model):
        super().__init__(trace, name, pool_name)
        if (model.model_type != "glm4_moe" or model.moe_group_count != 1
                or model.moe_topk_group_count != 1
                or type(model.moe_normalize_topk_probability) is not bool):
            raise NotImplementedError("GLM4 symbolic sigmoid routing requires its single-group source")
        self.model = model
        self.bias = trace.tensor(name + ":bias", (model.num_experts,), "fp32", persistent=True)

    def __call__(self, x, logits):
        model, rows = self.model, x.shape[0]
        if (x.shape != (rows, model.hidden_size) or x.dtype != "bf16"
                or logits.shape != (rows, model.num_experts) or logits.dtype != "fp32"):
            raise ValueError("GLM4 routing requires BF16 hidden states and FP32 logits/bias")
        node = self.node(OperatorType.VECTOR, {"tokens": rows, "experts": model.num_experts,
            "topk": model.num_experts_per_tok, "hidden": model.hidden_size,
            "intermediate": model.moe_intermediate_size}, "fp32", "moe_topk", {
                "source_component": "symbolic_glm4_sigmoid_topk",
                "source_program": "vllm_0_11_fp32_sigmoid_bias_topk",
                "mathematical_program": "fp32_sigmoid_bias_topk_flops_bytes_v1",
                "normalize_topk_probability": model.moe_normalize_topk_probability})
        return self.trace.call_outputs(node, (logits, self.bias), outputs=(
            ("weights", (rows, model.num_experts_per_tok), "fp32"),
            ("ids", (rows, model.num_experts_per_tok), "int32")))


class SymbolicCopy(SymbolicOperator):
    """Source copy_ into an existing view; no extra output allocation."""

    def __call__(self, source, destination, *, torch213_copy=False, contiguous_dram_copy=False, controls=()):
        self.trace._check_tensor(source)
        self.trace._check_tensor(destination)
        if source.shape != destination.shape or source.dtype != destination.dtype:
            raise ValueError("symbolic copy requires matching shapes and dtypes")
        if source.view.allocation_id == destination.view.allocation_id:
            raise NotImplementedError("symbolic overlapping copy needs explicit alias semantics")
        if any(stride == 0 and size != 1 for size, stride in zip(
                destination.shape, destination.view.strides_bytes, strict=True)):
            raise ValueError("symbolic copy destination cannot have broadcast write axes")
        if contiguous_dram_copy:
            if torch213_copy or not source.is_contiguous or not destination.is_contiguous:
                raise ValueError("analytical DRAM copy requires two contiguous views and no native service")
            node = self.node(OperatorType.MEMCPY, {}, source.dtype, None,
                {"algorithm": "d2d_dram_payload_bound", "direction": "d2d", "link": "dram",
                 "bytes": prod(source.shape) * source.view.element_bytes})
            return self.trace.call(node, (source,), shape=destination.shape, dtype=destination.dtype,
                out=destination, controls=controls)
        node = self.node(OperatorType.GATHER,
            {"elements": prod(source.shape), "rows": source.shape[0], "hidden": prod(source.shape[1:])},
            source.dtype, "gather", {"gather_factor": 1, "index_count": 0,
                "index_bytes": 8, "scattered": False, "materialized_output": True,
                **({"torch213_copy_views": (source.shape, source.view.strides_bytes, destination.view.strides_bytes,
                    source.view.offset_bytes, destination.view.offset_bytes)} if torch213_copy else {}),
                "symbolic_tensor_input_allocations": (source.view.allocation_id,),
                "symbolic_tensor_output_allocations": (destination.view.allocation_id,)})
        return self.trace.call(node, (source,), shape=destination.shape, dtype=destination.dtype,
            out=destination, controls=controls)



class SymbolicFillZero(SymbolicOperator):
    """Typed zero writes into an existing source-owned view."""
    def __call__(self, destination, *, torch213_fill=False, controls=()):
        self.trace._check_tensor(destination)
        if torch213_fill and not destination.is_contiguous:
            raise ValueError("Torch 2.13 zero fill requires a contiguous output")
        attributes = {"operation": "fill", "reads": 0, "writes": 1, "source_constant": 0,
            "source_input_layout": "contiguous" if destination.is_contiguous else "strided"}
        if torch213_fill:
            attributes.update(tensor_iterator_source="pytorch_2_13_sm90", source_input_layout="contiguous")
        node = self.node(OperatorType.ELEMENTWISE, {"elements": prod(destination.shape)}, destination.dtype,
            "elementwise", attributes)
        return self.trace.call(node, (), shape=destination.shape, dtype=destination.dtype, out=destination, controls=controls)

class SymbolicSiluAndMul(SymbolicOperator):
    def __init__(self, trace, name, pool_name, *, swiglu_limit=None, model_execution_version=None):
        super().__init__(trace, name, pool_name)
        if swiglu_limit is not None and (type(swiglu_limit) not in (int, float)
                or not isfinite(swiglu_limit) or swiglu_limit <= 0):
            raise ValueError("symbolic SwiGLU clamp must be finite and positive")
        self.swiglu_limit = swiglu_limit
        if model_execution_version is not None and model_execution_version not in (
                "vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_27_1", "vllm_0_30_0"):
            raise ValueError("symbolic SiLU requires its declared model source version")
        self.model_execution_version = model_execution_version

    def __call__(self, x):
        if x.shape[-1] % 2:
            raise ValueError("SiluAndMul requires an even gate/up width")
        width, rows = x.shape[-1] // 2, prod(x.shape[:-1])
        node = self.node(OperatorType.ACTIVATION,
            {"elements": rows * width, "tok": rows, "intermediate": width}, x.dtype, "silu",
            {**({} if self.swiglu_limit is None else {"swiglu_limit": self.swiglu_limit}),
             **({"model_execution_version": self.model_execution_version}
                 if self.model_execution_version is not None else {}),
             **({"source_input_layout": "contiguous"} if x.is_contiguous else {}),
             **({"clamp_16byte_aligned": x.view.offset_bytes % 16 == 0}
                 if self.model_execution_version == "vllm_0_30_0" and self.swiglu_limit is not None else {})})
        return self.trace.call(node, (x,), shape=(*x.shape[:-1], width), dtype=x.dtype)


@dataclass(frozen=True)
class H200V41LinearSource:
    """vLLM 0.30 default CUDA MXFP8 selector on SM90, default environment."""
    multiprocessors: int

    def __post_init__(self):
        if type(self.multiprocessors) is not int or self.multiprocessors < 1:
            raise ValueError("Marlin source requires a positive SM count")


class SymbolicBlockFP8Linear(SymbolicOperator):
    """Declared group128 FP32 or group32 UE8M0 scales, BF16 input/output.

    Per-token quantized input and its scales live inside the linear wrapper.
    The logical profile permits a final partial output block and describes
    only live scale payload, not actual row/column-major allocation padding.
    Neither profile selects an installed FP8 library.
    """

    def __init__(self, trace, name, pool_name, in_features, out_features, *, source_profile):
        super().__init__(trace, name, pool_name)
        profiles = ("vllm_0_30_row_major_group128_fp32", "vllm_0_30_logical_group128_fp32",
            "vllm_0_30_mxfp8_group32_ue8m0")
        self.marlin = source_profile if type(source_profile) is H200V41LinearSource else None
        if self.marlin is not None:
            source_profile = "vllm_0_30_mxfp8_group32_ue8m0"
        if source_profile not in profiles:
            raise NotImplementedError("block-FP8 symbolic linear requires an explicit supported scale layout")
        self.logical_only = source_profile == "vllm_0_30_logical_group128_fp32"
        self.group_size = 32 if source_profile == "vllm_0_30_mxfp8_group32_ue8m0" else 128
        self.scale_dtype = "uint8" if self.group_size == 32 else "fp32"
        if (any(type(d) is not int or d <= 0 for d in (in_features, out_features))
                or in_features % self.group_size or (not self.logical_only and out_features % self.group_size)):
            raise ValueError("block-FP8 symbolic linear requires whole weight groups")
        self.in_features, self.out_features = in_features, out_features

    def __call__(self, x, *, controls=()):
        if len(x.shape) != 2 or x.shape[-1] != self.in_features or x.dtype != "bf16":
            raise NotImplementedError("block-FP8 symbolic linear requires matching BF16 matrix rows")
        # per_token_group_quant_fp8 reads x.stride(0) explicitly and only
        # requires contiguous groups along the last axis. A latent prefix
        # sliced from MLA's wider KV workspace therefore needs no copy.
        unit_stride_rows = (x.view.strides_bytes[1] == x.view.element_bytes
            and x.view.strides_bytes[0] >= self.in_features * x.view.element_bytes)
        if not x.is_contiguous and not (self.logical_only and unit_stride_rows):
            raise NotImplementedError("block-FP8 symbolic linear requires contiguous BF16 groups")
        rows = x.shape[0]
        if self.marlin is not None:
            # apply_mxfp8_marlin_linear: W8A16. Supported V4.1 shards need no
            # per-call K pad or output slice. Refuse to invent a padding copy.
            n, k = self.out_features, self.in_features
            if not ((n % 64 == 0 and k % 128 == 0) or (n % 128 == 0 and k % 64 == 0)):
                raise NotImplementedError("V4.1 Marlin shard needs physical activation or output padding")
            node = self.node(OperatorType.LINEAR, {"b": 1, "m": rows, "n": n, "k": k},
                "bf16", "gemm", {"has_bias": False, "weight_dtype": "fp8", "weight_group_size": 32,
                    "symbolic_scale_layout": "mxfp8_group32_ue8m0", "source_marlin_w8a16": True})
            sms = self.marlin.multiprocessors
            weight = self.trace.parameter_view(self.name + ":repacked-weight", (k // 16, 4 * n), "int32")
            scales = self.trace.parameter_view(self.name + ":e8m0-scales", (k // 32, n), "uint8")
            locks = self.trace.module_buffer(self.name + ":stream-k-locks", (sms,), "int32")
            output = self.trace.tensor(node.node_id + ":output", (rows, n), "bf16")
            # marlin.cu allocates this FP32 buffer once per wrapper, across M launches.
            scratch = self.trace.tensor(node.node_id + ":global-reduce",
                (sms, min(-(-rows // 16) * 16, 64), 256), "fp32")
            return self.trace.call(node, (x, locks), shape=output.shape, dtype=output.dtype, out=output,
                writes=(scratch, locks), parameters=(weight, scales), controls=controls), None
        node = self.node(OperatorType.LINEAR, {"b": 1, "m": rows,
            "n": self.out_features, "k": self.in_features}, x.dtype, "gemm", {
                "has_bias": False, "weight_dtype": "fp8", "weight_group_size": self.group_size,
                "weight_quantization": (BLOCK_FP8_WEIGHT_QUANTIZATION if self.group_size == 128
                    else "mxfp8_e4m3_block32x32_act1x32_dynamic_ue8m0"),
                "symbolic_scale_layout": ("mxfp8_group32_ue8m0" if self.group_size == 32 else
                    "logical_group128_fp32" if self.logical_only else "row_major_group128_fp32"),
                # A unit last stride admits the Triton producer. Only a
                # contiguous matrix admits the flat CUDA group iterator.
                "source_quant_input_contiguous": x.is_contiguous,
                "source_quant_row_stride": x.view.strides_bytes[0] // x.view.element_bytes,
                **({"source_component": "symbolic_block_fp8_linear", "symbolic_workspace_complete": False}
                    if self.logical_only else {})})
        if self.logical_only:
            # apply_weights quantizes before apply_block_scaled_mm allocates
            # C. Ordinary wrapper locals retain both temporaries until return.
            quant_input = self.trace.tensor(node.node_id + ":quant_input", x.shape, "fp8")
            quant_scales = self.trace.tensor(node.node_id + ":quant_scales",
                (rows, self.in_features // self.group_size), self.scale_dtype)
            result = self.trace.call(node, (x,), shape=(rows, self.out_features), dtype="bf16", controls=controls)
            return result, None
        # The original QuantFP8 wrapper returns Q/scales before the matrix
        # allocates C. Keep their source order and ordinary local lifetimes.
        quant_input = self.trace.tensor(node.node_id + ":quant_input", x.shape, "fp8")
        quant_scales = self.trace.tensor(node.node_id + ":quant_scales",
            (rows, self.in_features // self.group_size), self.scale_dtype)
        output = self.trace.tensor(node.node_id + ":output", (rows, self.out_features), "bf16")
        result = self.trace.call(node, (x,), shape=output.shape, dtype=output.dtype, out=output, controls=controls)
        return result, None


class SymbolicTorchBinary(SymbolicOperator):
    """Fresh BF16 output of an ATen binary iterator on two physical matrix views."""

    def __call__(self, left, right, *, operation="add"):
        if (left.dtype != "bf16" or right.dtype != left.dtype or len(left.shape) != 2
                or right.shape not in (left.shape, (left.shape[0], 1))
                or operation not in ("add", "sub", "mul")):
            raise ValueError("row binary requires BF16 matrices with matching or broadcast row operands")
        from math import gcd
        # A fresh CUDA allocation is at least 256B aligned. A view inherits
        # that base plus its byte offset. CUDALoops caps vector access at 16B.
        rows, columns = left.shape
        node = self.node(OperatorType.ELEMENTWISE, {"elements": rows * columns}, "bf16",
            "add" if operation == "add" else "elementwise", {
                "operation": "add" if operation == "sub" else operation, "reads": 2, "writes": 1,
                "pointwise_source_operation": operation, "source_rows": rows,
                "source_input_strides_bytes": (left.view.strides_bytes,
                    (right.view.strides_bytes[0], 0) if right.shape != left.shape else right.view.strides_bytes),
                "source_address_alignments": (16, gcd(16, left.view.offset_bytes), gcd(16, right.view.offset_bytes))})
        return self.trace.call(node, (left, right), shape=left.shape, dtype=left.dtype)


class SymbolicAdd(SymbolicOperator):
    def __call__(self, left, right):
        if left.shape != right.shape or left.dtype != right.dtype:
            raise ValueError("symbolic add requires equal input shape and dtype")
        node = self.node(OperatorType.ELEMENTWISE, {"elements": prod(left.shape)}, left.dtype, "add",
            {"operation": "add", "reads": 2, "writes": 1})
        return self.trace.call(node, (left, right), shape=left.shape, dtype=left.dtype)


class SymbolicTorchSigmoid(SymbolicOperator):
    """Torch 2.13 sigmoid on a contiguous BF16 input with a fresh output."""

    def __call__(self, x):
        self.trace._check_tensor(x)
        if x.dtype != "bf16" or not x.is_contiguous or x.view.offset_bytes % 32:
            raise NotImplementedError("eager SM90 sigmoid requires a sector-aligned contiguous BF16 tensor")
        node = self.node(OperatorType.ELEMENTWISE, {"elements": prod(x.shape)}, x.dtype, "elementwise", {
            "operation": "unary", "reads": 1, "writes": 1,
            "source_component": "torch213_bf16_contiguous_aligned_sigmoid"})
        return self.trace.call(node, (x,), shape=x.shape, dtype=x.dtype)


class SymbolicScalarMultiply(SymbolicOperator):
    """One tensor/Python-scalar multiply, preserving source in-place output."""

    def __init__(self, trace, name, pool, scalar, *, inplace=True):
        super().__init__(trace, name, pool)
        if type(scalar) not in (float, int) or not isfinite(scalar) or scalar <= 0:
            raise ValueError("symbolic routed output scale must be a finite positive scalar")
        self.scalar = float(scalar)
        if type(inplace) is not bool:
            raise TypeError("symbolic scalar multiply requires an explicit boolean storage contract")
        self.inplace = inplace

    def __call__(self, x):
        self.trace._check_tensor(x)
        if self.scalar == 1.0 and self.inplace:
            return x
        node = self.node(OperatorType.ELEMENTWISE, {"elements": prod(x.shape)}, x.dtype, "elementwise", {
            "operation": "unary", "reads": 1, "writes": 1, "scalar_value": self.scalar,
            "scalar_input_contiguous_aligned_32": x.is_contiguous and x.view.offset_bytes % 32 == 0})
        return self.trace.call(node, (x,), shape=x.shape, dtype=x.dtype, out=x if self.inplace else None)


class SymbolicRowParallelLinear:
    """A rank-local projection followed by its declared TP all-reduce.

    Keeps reduction inside the Linear call frame, preserving the original
    model forward and releasing the partial when the helper returns. The
    ordinary fresh-output collective branch does not bind a CUDA provider.
    """

    def __init__(self, projection, group, config, *, inplace=False):
        if (not isinstance(projection, (SymbolicLinear, SymbolicBlockFP8Linear))
                or not isinstance(group, ForwardCollectiveGroup)
                or not any(projection.trace is trace for trace in group.traces)
                or not isinstance(config, (CollectiveConfig, SourceCollective)) or config.operation != "all_reduce"):
            raise ValueError("row-parallel reduction requires its projection's rank group and all-reduce config")
        if type(inplace) is not bool:
            raise TypeError("row-parallel collective alias requires an explicit boolean")
        self.projection, self.group, self.config, self.inplace = projection, group, config, inplace

    def __call__(self, x):
        partial, bias = self.projection(x)
        output = self.group.call(self.projection.name + ":all-reduce", partial,
            pool_name=self.projection.pool_name, config=self.config, inplace=self.inplace)
        return output, bias


VLLM030_GPU_MODEL_RUNNER_TOPK_CONTEXT = "vllm_0_30_gpu_model_runner_set_forward_context"


class SymbolicSoftmaxTopK(SymbolicOperator):
    """vLLM FusedTopKRouter public tensors; no routing values are computed."""

    def __init__(self, trace, name, pool_name, model, *, model_execution_version="vllm_0_30_0",
                 source_forward_context=None):
        super().__init__(trace, name, pool_name)
        if model.model_type != "qwen3_moe" or type(model.moe_normalize_topk_probability) is not bool:
            raise ValueError("softmax top-k requires explicit Qwen3 MoE normalization semantics")
        if model_execution_version not in ("vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_30_0"):
            raise NotImplementedError("softmax top-k requires its version-bound source program")
        self.model = model
        self.model_execution_version = model_execution_version
        if source_forward_context is not None and (model_execution_version != "vllm_0_30_0"
                or source_forward_context != VLLM030_GPU_MODEL_RUNNER_TOPK_CONTEXT):
            raise ValueError("TopK padding context requires its exact version-bound runner source")
        self.source_forward_context = source_forward_context

    def __call__(self, x, logits):
        model, rows = self.model, x.shape[0]
        if (x.shape != (rows, model.hidden_size) or x.dtype != "bf16"
                or logits.shape != (rows, model.num_experts) or logits.dtype != "bf16"):
            raise ValueError("Qwen3 router requires BF16 hidden states and gate logits")
        fp32_source = self.model_execution_version == "vllm_0_11_0"
        source024 = self.model_execution_version == "vllm_0_24_0"
        source018 = self.model_execution_version == "vllm_0_18_0"
        if fp32_source:
            logits = SymbolicFloat32Cast(self.trace, self.name + ":logits-float", self.pool_name)(
                logits, vllm011_router_topk=model.num_experts_per_tok)
        # GPUModelRunner.execute_model omits is_padding when setting the
        # forward context; set_forward_context's source default is None.
        # This is distinct from GPU-v2's gpu/model_runner.py row mask, and
        # does not depend on the VLLM_MOE_SKIP_PADDING environment value.
        context_inputs = ({} if self.source_forward_context is None else {
            "source_topk_padding_mask_program": self.source_forward_context,
            "source_topk_padding_mask": None})
        if self.model_execution_version == "vllm_0_30_0":
            # topkGating reads consecutive vectors of logits. Expert weights
            # and the partition of the later MLP cannot prove this layout.
            context_inputs.update(source_model_execution_version=self.model_execution_version,
                source_input_layout=("contiguous_aligned_16"
                    if logits.is_contiguous and logits.view.offset_bytes % 16 == 0
                    and model.num_experts * logits.view.element_bytes % 16 == 0 else "unbound"))
        node = self.node(OperatorType.VECTOR, {"tokens": rows, "experts": model.num_experts,
            "topk": model.num_experts_per_tok, "hidden": model.hidden_size,
            "intermediate": model.moe_intermediate_size}, "fp32" if fp32_source else "bf16", "moe_topk", {
                "source_component": "symbolic_softmax_topk",
                "source_program": "vllm_0_11_fp32_softmax_topk" if fp32_source else "vllm_0_18_bf16_softmax_topk" if source018 else "vllm_0_24_bf16_softmax_topk" if source024 else "vllm_0_30_bf16_softmax_topk",
                "mathematical_program": "fp32_softmax_topk_flops_bytes_v1" if fp32_source else "bf16_softmax_topk_public_math_v1" if source024 or source018 else "bf16_softmax_topk_flops_bytes_v1",
                "normalize_topk_probability": model.moe_normalize_topk_probability,
                **context_inputs,
                **({"stage": "route", "discarded_score_output_allocation_known": False} if source018 else {}),
                **({"symbolic_workspace_complete": False} if source024 or source018 else {})})
        # fused_topk returns three allocations; _compute_routing discards the
        # INT32 token_expert_indices local when returning weights and IDs.
        outputs = (
            ("weights", (rows, model.num_experts_per_tok), "fp32"),
            ("ids", (rows, model.num_experts_per_tok), "int32"),
            ("token_expert_indices", (rows, model.num_experts_per_tok), "int32"))
        if source018:
            # out_flag=False suppresses writes to the third FP32 score port.
            # Its host allocation is unbound, not an INT32 token-index matrix
            # and not a known zero-sized allocation.
            outputs = (("weights", (rows, model.num_experts_per_tok), "bf16"), outputs[1])
        if fp32_source and model.moe_normalize_topk_probability:
            #0.11 Python divides freshly allocated raw weights by their row
            # sums. These public temporaries coexist with the result and the
            # outer fused_topk's FP32 logits. This is not a fused-launch claim.
            outputs += (("raw_weights", (rows, model.num_experts_per_tok), "fp32"),
                ("selected_weight_sum", (rows, 1), "fp32"))
        result = self.trace.call_outputs(node, (logits,), outputs=outputs)
        return result[0], result[1]


class SymbolicExpertOwnerMask(SymbolicOperator):
    """Ascend AllGather dispatcher: map[ids] != -1, then fresh BF16 multiply."""

    def __init__(self, trace, name, pool, model, *, expert_rank, expert_parallel_size):
        super().__init__(trace, name, pool)
        if (type(expert_parallel_size) is not int or expert_parallel_size < 2
                or type(expert_rank) is not int or not 0 <= expert_rank < expert_parallel_size
                or model.num_experts % expert_parallel_size):
            raise ValueError("Ascend owner mask requires evenly partitioned linear expert ownership")
        self.model = model
        self.expert_rank = expert_rank
        self.bind_parameters()

    def bind_parameters(self):
        self.expert_map = self.trace.tensor(self.name + ":expert-map", (self.model.num_experts,), "int32", persistent=True)

    def __call__(self, weights, ids):
        rows, topk = weights.shape
        model = self.model
        if weights.dtype != "bf16" or ids.dtype != "int32" or ids.shape != weights.shape or topk != model.num_experts_per_tok:
            raise ValueError("Ascend owner mask requires BF16 weights and INT32 top-k IDs")
        node = self.node(OperatorType.VECTOR, {"tokens": rows, "experts": model.num_experts,
            "topk": topk, "hidden": model.hidden_size, "intermediate": model.moe_intermediate_size}, "bf16", "moe_topk", {
                "source_component": "symbolic_expert_owner_mask", "source_program": "vllm_0_18_bf16_softmax_topk",
                "mathematical_program": "bf16_softmax_topk_public_math_v1", "stage": "owner_mask",
                "normalize_topk_probability": model.moe_normalize_topk_probability,
                "expert_rank": self.expert_rank,
                "symbolic_workspace_complete": False})
        outputs = self.trace.call_outputs(node, (weights, ids, self.expert_map), outputs=(
            ("masked_weights", weights.shape, "bf16"), ("mapped_ids", ids.shape, "int32"),
            ("owner_mask", ids.shape, "bool")))
        return outputs[0]


class SymbolicK3AttentionResidual(SymbolicOperator):
    """AttnRes's fresh output, prefix mutation and block-buffer alias."""

    def __init__(self, trace, name, pool, model, *, blocks, write=-1, output_norm=True, capacity=None):
        super().__init__(trace, name, pool)
        self.width = model.hidden_size
        self.capacity = (-(-model.num_hidden_layers // model.kimi_k3_semantics.attention_residual_block_size)
            if capacity is None else capacity)
        self.blocks, self.write, self.output_norm = blocks, write, output_norm

    def __call__(self, prefix, delta, blocks):
        rows = prefix.shape[0]
        if (prefix.shape != (rows, self.width) or prefix.dtype != "bf16"
                or blocks.shape != (rows, self.capacity, self.width) or blocks.dtype != "bf16"
                or not 0 <= self.blocks <= self.capacity or not -1 <= self.write < self.capacity
                or (delta is not None and (delta.shape != prefix.shape or delta.dtype != prefix.dtype))):
            raise ValueError("K3 AttnRes requires matching BF16 prefix/delta and block backing: "
                f"prefix={prefix.shape}/{prefix.dtype}, blocks={blocks.shape}/{blocks.dtype}, "
                f"capacity={self.capacity}, num_blocks={self.blocks}, write={self.write}")
        node = self.node(OperatorType.VECTOR, {"rows": rows, "hidden": self.width,
            "elements": rows * self.width}, "bf16", "kimi_k3_attn_res", {
                "source_component": "vllm_0_30_kimi_k3_attention_residual",
                "num_blocks": self.blocks, "block_write_idx": self.write,
                "block_capacity": self.capacity, "has_delta": delta is not None,
                "apply_output_norm": self.output_norm, "symbolic_workspace_complete": False})
        inputs = (prefix,) + (() if delta is None else (delta,))
        if self.blocks:
            inputs += (blocks.narrow(1, 0, self.blocks),)
        writes = (() if delta is None else (prefix,))
        if self.write >= 0:
            writes += (blocks.narrow(1, self.write, 1),)
        return self.trace.call(node, inputs, shape=prefix.shape, dtype="bf16", writes=writes)


class SymbolicK3SiTU(SymbolicOperator):
    def __init__(self, trace, name, pool, model):
        super().__init__(trace, name, pool)
        self.source = model.kimi_k3_semantics

    def __call__(self, x):
        rows, packed = x.shape
        if x.dtype != "bf16" or packed % 2:
            raise ValueError("K3 SiTU requires BF16 packed gate/up rows")
        width = packed // 2
        node = self.node(OperatorType.ACTIVATION, {"rows": rows, "intermediate": width,
            "elements": rows * width}, "bf16", "kimi_k3_situ", {
                "source_component": "vllm_0_30_kimi_k3_ordinary_mlp",
                "activation_beta": self.source.activation_situ_beta,
                "activation_linear_beta": self.source.activation_situ_linear_beta,
                "symbolic_workspace_complete": False})
        return self.trace.call(node, (x,), shape=(rows, width), dtype="bf16")


class SymbolicK3Routing(SymbolicOperator):
    def __init__(self, trace, name, pool, model):
        super().__init__(trace, name, pool)
        self.model = model

    def __call__(self, logits):
        model, rows = self.model, logits.shape[0]
        if logits.shape != (rows, model.num_experts) or logits.dtype != "fp32":
            raise ValueError("K3 routing requires the FP32 gate output")
        node = self.node(OperatorType.VECTOR, {"rows": rows, "experts": model.num_experts,
            "topk": model.num_experts_per_tok, "elements": rows * model.num_experts}, "fp32", "kimi_k3_moe_route", {
                "source_component": "vllm_0_30_kimi_k3_native_marlin_moe",
                "routing_source": "vllm_0_30_k3_modular_router_default_fused",
                "expert_id_selection": "score_topk", "score_function": "sigmoid",
                "expert_group_count": 1, "topk_group_count": 1,
                "normalize_topk_probability": True, "routed_scaling_factor": model.routed_scaling_factor,
                "symbolic_workspace_complete": False})
        return self.trace.call_outputs(node, (logits,), outputs=(
            ("weights", (rows, model.num_experts_per_tok), "fp32"),
            ("ids", (rows, model.num_experts_per_tok), "int32")))


class SymbolicK3Experts(SymbolicOperator):
    def __init__(self, trace, name, pool, model, *, resolution, invocation_id, layer_index,
                 tp_size=1, tensor_rank=0, expert_parallel_size=1, data_parallel_size=1, data_rank=0):
        super().__init__(trace, name, pool)
        self.model, self.resolution, self.invocation_id = model, resolution, invocation_id
        self.module = f"language_model.model.layers.{layer_index}.block_sparse_moe.experts"
        if model.weight_dtype_for_module(self.module, "RoutedExperts") != "mxfp4":
            raise NotImplementedError("K3 symbolic experts require the checkpoint MXFP4 source branch")
        if (type(tp_size) is not int or tp_size < 1 or model.moe_intermediate_size % tp_size
                or type(tensor_rank) is not int or not 0 <= tensor_rank < tp_size
                or type(data_parallel_size) is not int or data_parallel_size < 1
                or type(data_rank) is not int or not 0 <= data_rank < data_parallel_size
                or type(expert_parallel_size) is not int or expert_parallel_size not in (1, tp_size * data_parallel_size)):
            raise ValueError("K3 experts require whole logical TP intermediate shards and a valid lane")
        from .shape_inference import infer_gemm_dimensions
        self.intermediate = infer_gemm_dimensions(model, "experts.w2_weight", 1,
            tp_size=tp_size if expert_parallel_size == 1 else 1)[2]
        expert_tp = tp_size * data_parallel_size if expert_parallel_size == 1 else 1
        if expert_parallel_size == 1:
            if (model.moe_intermediate_size % expert_tp or self.intermediate % data_parallel_size
                    or self.intermediate // data_parallel_size % 64):
                raise ValueError("K3 DP experts require whole logical and physical intermediate shards")
            self.intermediate //= data_parallel_size
        self.tp_size, self.tensor_rank = tp_size, tensor_rank
        self.data_size, self.data_rank, self.expert_tp = data_parallel_size, data_rank, expert_tp
        self.ep_size = expert_parallel_size
        self.expert_rank = 0 if expert_parallel_size == 1 else data_rank * tp_size + tensor_rank
        from .expert_execution import expert_frame
        frame = expert_frame()
        self.independent = frame is not None
        if frame is None:
            self.owned = linear_expert_partition(model.num_experts, expert_parallel_size, self.expert_rank)
        else:
            shard = frame.shard(trace, resolution)
            self.invocation_id = resolution.routing_provenance["moe_invocation_id"]
            self.ep_size, self.expert_rank = len(shard.participants), shard.owner
            self.owned = shard.layout.expert_ids
            self.intermediate = shard.intermediate

    def __call__(self, x, weights, ids):
        model, source, rows = self.model, self.model.kimi_k3_semantics, x.shape[0]
        counts = self.resolution.tokens_per_expert
        if (x.shape != (rows, source.routed_expert_hidden_size) or x.dtype != "bf16"
                or weights.shape != (rows, model.num_experts_per_tok) or weights.dtype != "fp32"
                or ids.shape != weights.shape or ids.dtype != "int32"
                or len(counts) != model.num_experts or sum(counts) != rows * model.num_experts_per_tok):
            raise ValueError("K3 experts require the latent, typed route outputs and a conserved explicit histogram")
        node = self.node(OperatorType.FUSED_MOE, {"tokens": rows, "experts": model.num_experts,
            "topk": model.num_experts_per_tok, "hidden": source.routed_expert_hidden_size,
            "intermediate": self.intermediate}, "bf16", "full", {
                "source_component": "vllm_0_30_kimi_k3_marlin_experts", "module_path": self.module,
                **({"expert_placement_strategy": "linear"} if self.ep_size > 1 or self.independent else {}),
                "moe_invocation_id": self.invocation_id, "routing_provenance": dict(self.resolution.routing_provenance),
                "tokens_per_expert": counts,
                "local_tokens_per_expert": SymbolicRoutedExperts.local_counts(counts, self.owned),
                "expert_parallel_size": self.ep_size, "expert_rank": self.expert_rank, "owned_experts": self.owned,
                "expert_weight_tile_rows": None, "activation_beta": source.activation_situ_beta,
                "activation_linear_beta": source.activation_situ_linear_beta,
                "routed_scaling_factor": model.routed_scaling_factor, "symbolic_workspace_complete": False,
                **({"tensor_parallel_size": self.tp_size,
                    "source_tensor_parallel_rank": self.tensor_rank,
                    "expert_tensor_parallel_size": self.expert_tp,
                    "expert_tensor_rank": 0 if self.ep_size > 1 and not self.independent else self.data_rank * self.tp_size + self.tensor_rank,
                    "logical_intermediate": model.moe_intermediate_size // self.expert_tp,
                    "expert_output_is_reduced": False} if self.tp_size > 1 or self.data_size > 1 else {}),
                **({"source_data_parallel_size": self.data_size, "source_data_parallel_rank": self.data_rank}
                    if self.data_size > 1 else {})})
        return self.trace.call(node, (x, weights, ids), shape=x.shape, dtype=x.dtype)


class SymbolicK3Stage(SymbolicOperator):
    """Existing source primitive with explicit public output/mutation ports.

    This records tensor boundaries, not a prebuilt model graph. Dependencies
    and lifetime come from the actual forward's handles; callee scratch stays
    incomplete wherever the source contract does not describe it.
    """

    def __init__(self, trace, name, pool, *, variant, shape, attributes):
        super().__init__(trace, name, pool)
        self.variant, self.shape, self.attributes = variant, shape, attributes

    def __call__(self, *inputs, shape, dtype="bf16", out=None, writes=(), workspace=(), controls=()):
        node = self.node(OperatorType.VECTOR, self.shape, "bf16", self.variant,
            {**self.attributes, "symbolic_workspace_complete": False})
        scratch = tuple(self.trace.tensor(self.trace.unique_name(self.name + ":" + role), layout, dt)
            for role, layout, dt in workspace)
        return self.trace.call(node, inputs, shape=shape, dtype=dtype, out=out, writes=(*writes, *scratch), controls=controls)

    def trace_vllm030_chunk_source_body(self, q, k, v, raw_gate, raw_beta, initial_state,
            query_start, chunk_indices, chunk_offsets, final_state, *, source_spec, source_attributes):
        """Explicit nine-submission KDA source storage; no automatic lowering.

        Caller supplies actual cached metadata and the existing fresh final
        target. Its earlier caller allocation is retained; this is not an
        assertion of upstream allocator timing, compiler scratch or native ABI.
        """
        from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelSpec, KernelType
        from astermind.engine.compute.uni3sim.src.kernel.predictors.vector import (kimi_k3_kda_prefill_logical_work,
            kimi_k3_kda_mixed_logical_work, kimi_k3_kda_context_prefill_logical_work)
        owners = {"kimi_k3_kda_prefill": kimi_k3_kda_prefill_logical_work,
            "kimi_k3_kda_mixed": kimi_k3_kda_mixed_logical_work,
            "kimi_k3_kda_context_prefill": kimi_k3_kda_context_prefill_logical_work}
        if (type(source_spec) is not KernelSpec or source_spec.kind is not KernelType.VECTOR
                or source_spec.hardware_id != "nvidia_h200" or source_spec.dtype != "bf16"
                or source_spec.launch is not None or source_spec.variant not in owners
                or source_spec.variant != self.variant or source_spec.attributes["stage"] != "chunk"
                or any(source_spec.shape[name] != self.shape[name] for name in ("rows", "heads", "head_dim"))
                or any(source_spec.attributes[name] != self.attributes[name] for name in
                    ("stage", "state_indices", "state_pool_slots", "query_start_loc", "has_initial_state", "gate_lower_bound"))):
            raise ValueError("KDA source body requires its exact existing unbound parent and caller")
        logical = owners[source_spec.variant](source_spec)
        rows, heads, dim = (source_spec.shape[name] for name in ("rows", "heads", "head_dim"))
        lengths, chunks = logical["query_lengths"], logical["chunks"]
        tensors = (q, k, v, raw_gate, raw_beta, initial_state, query_start, chunk_indices, chunk_offsets, final_state)
        for tensor in tensors:
            self.trace._check_tensor(tensor)
        expected_indices = tuple((sequence, chunk) for sequence, length in enumerate(lengths)
            for chunk in range((length + 63) // 64))
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + (length + 63) // 64)
        expected = {"model_execution_version": "vllm_0_30_0",
            "source_norm_backend": "l2norm_fwd_kernel2", "source_use_qk_l2norm_in_kernel": True,
            "source_output_final_state": True, "source_out": "original_v",
            "source_metadata_state": "cached_actual_cu_seqlens_identity",
            "source_query_start_view_id": query_start.view.view_id,
            "source_chunk_indices": expected_indices, "source_chunk_offsets": tuple(offsets)}
        if (type(source_attributes) not in (dict, MappingProxyType) or set(source_attributes) != set(expected)
                or any(type(source_attributes[name]) is not type(value) or source_attributes[name] != value
                    for name, value in expected.items()) or source_spec.attributes["gate_lower_bound"] != -5):
            raise ValueError("KDA source body requires explicit prepared safe-gate/norm/metadata caller facts")
        dense = (1, rows, heads, dim)
        if (any(tensor.shape != dense or tensor.dtype != "bf16" or not tensor.is_contiguous
                for tensor in (q, k, v, raw_gate))
                or raw_beta.shape != (1, rows, heads) or raw_beta.dtype != "bf16"
                or initial_state.shape != (len(lengths), heads, dim, dim) or initial_state.dtype != "fp32"
                or not initial_state.is_contiguous or final_state.shape != initial_state.shape
                or final_state.dtype != "fp32" or not final_state.is_contiguous
                or query_start.shape != (len(lengths) + 1,) or query_start.dtype != "int32"
                or chunk_indices.shape != (chunks, 2) or chunk_indices.dtype != "int32"
                or chunk_offsets.shape != (len(lengths) + 1,) or chunk_offsets.dtype != "int64"
                or any(not tensor.is_contiguous for tensor in (query_start, chunk_indices, chunk_offsets))
                or v.view.allocation_id in {tensor.view.allocation_id for tensor in tensors if tensor is not v}
                or final_state.view.allocation_id in {tensor.view.allocation_id for tensor in tensors[:-1]}
                or self.trace._writers[final_state.view.allocation_id] is not None
                or self.trace._readers[final_state.view.allocation_id]):
            raise ValueError("KDA source body requires exact dense source ports, cached typed metadata and fresh FP32 final target")
        parent = {name: source_spec.attributes[name] for name in source_spec.attributes}
        dynamic = {**parent, **source_attributes, "source_component": "symbolic_vllm030_kda_chunk_stage",
            "source_parent_variant": self.variant, "source_parent_name": self.name,
            "symbolic_workspace_complete": False, "source_native_memory_ABI_bound": False,
            "source_compiler_resources_bound": False, "source_complete_worker_peak": False}

        def node(role, dtype, reads, writes):
            operator = SymbolicOperator(self.trace, self.name + ":" + role, self.pool_name)
            regions = {"intra_sub_chunk": "Aqk_diagonal16_blocks_and_FP32_Akkd_live_rows",
                "inter_solve": "Aqk_lower_off_diagonal16_blocks_and_Akk_lower_block_triangle"}
            return operator.node(OperatorType.VECTOR, self.shape, dtype, "kda_chunk_" + role,
                {**dynamic, "source_stage_role": role, "memory_input_roles": reads, "memory_output_roles": writes,
                    **({"source_partial_write_regions": regions[role]} if role in regions else {})})

        qn = self.trace.call(node("q_l2norm", "bf16", ("q",), ("q_normalized",)),
            (q,), shape=dense, dtype="bf16")
        kn = self.trace.call(node("k_l2norm", "bf16", ("k",), ("k_normalized",)),
            (k,), shape=dense, dtype="bf16", controls=(qn,))
        parameters = (self.trace.parameter_view(self.name + ":A_log", (heads,), "fp32"),
            self.trace.parameter_view(self.name + ":dt_bias", (heads * dim,), "fp32"))
        gate, beta = self.trace.call_outputs(node("gate_cumsum_beta", "fp32",
            ("raw_gate", "raw_beta", "query_start", "chunk_indices", "A_log", "dt_bias"),
            ("cumulative_gate_log2", "sigmoid_beta")), (raw_gate, raw_beta, query_start, chunk_indices),
            outputs=(("gate", dense, "fp32"), ("beta", (1, rows, heads), "fp32")),
            controls=(kn,), parameters=parameters)
        Aqk = self.trace.tensor(self.trace.unique_name(self.name + ":Aqk"), (1, rows, heads, 64), "bf16")
        Akk = self.trace.tensor(self.trace.unique_name(self.name + ":Akk"), Aqk.shape, "bf16")
        Akkd = self.trace.tensor(self.trace.unique_name(self.name + ":Akkd"), (1, rows, heads, 16), "fp32")
        self.trace.call(node("zero_Akk", "bf16", (), ("Akk",)), (),
            shape=Akk.shape, dtype="bf16", out=Akk, controls=(gate, beta))
        self.trace.call(node("intra_sub_chunk", "fp32",
            ("q_normalized", "k_normalized", "gate", "beta", "query_start", "chunk_indices"), ("Akkd", "Aqk")),
            (qn, kn, gate, beta, query_start, chunk_indices), shape=Akkd.shape, dtype="fp32",
            out=Akkd, writes=(Aqk,), controls=(Akk,))
        self.trace.call(node("inter_solve", "bf16",
            ("q_normalized", "k_normalized", "gate", "beta", "Akkd", "query_start", "chunk_indices"), ("Akk", "Aqk")),
            (qn, kn, gate, beta, Akkd, query_start, chunk_indices), shape=Akk.shape, dtype="bf16", out=Akk, writes=(Aqk,))
        del Akkd
        w, u, kg = self.trace.call_outputs(node("recompute_w_u", "bf16",
            ("k_normalized", "v", "beta", "Akk", "gate", "query_start", "chunk_indices"), ("w", "u", "kg")),
            (kn, v, beta, Akk, gate, query_start, chunk_indices),
            outputs=(("w", dense, "bf16"), ("u", dense, "bf16"), ("kg", dense, "bf16")))
        del Akk
        h = self.trace.tensor(self.trace.unique_name(self.name + ":chunk_h"), (1, chunks, heads, dim, dim), "bf16")
        v_new = self.trace.tensor(self.trace.unique_name(self.name + ":v_new"), dense, "bf16")
        self.trace.call(node("state", "bf16",
            ("kg", "w", "u", "gate", "initial_state", "query_start", "chunk_offsets"), ("chunk_h", "v_new", "final_state")),
            (kg, w, u, gate, initial_state, query_start, chunk_offsets), shape=h.shape, dtype="bf16",
            out=h, writes=(v_new, final_state))
        del w, u, kg
        output = self.trace.call(node("output", "bf16",
            ("q_normalized", "v_new", "gate", "chunk_h", "Aqk", "query_start", "chunk_indices"), ("output_original_v",)),
            (qn, v_new, gate, h, Aqk, query_start, chunk_indices), shape=dense, dtype="bf16", out=v)
        return output, final_state



def unquantized_expert_source_metadata(model, resolution, invocation_id, *, rows,
        expert_parallel_size, expert_rank, shard=None, local_projections=None):
    """Project the current routing onto this rank, retaining per-call provenance."""
    from .runtime_inputs import ExpertRoutingResolution
    if (not isinstance(resolution, ExpertRoutingResolution) or type(rows) is not int or rows <= 0
            or type(expert_parallel_size) is not int or expert_parallel_size < 1
            or type(expert_rank) is not int or not 0 <= expert_rank < expert_parallel_size):
        raise ValueError("expert source metadata requires its typed routing and placement")
    counts = resolution.tokens_per_expert
    if len(counts) != model.num_experts or sum(counts) != rows * model.num_experts_per_tok:
        raise ValueError("expert histogram must conserve every top-k assignment: "
            f"invocation={invocation_id!r}, rows={rows}, topk={model.num_experts_per_tok}, "
            f"experts={len(counts)}, assignments={sum(counts)}, "
            f"provenance={dict(resolution.routing_provenance)!r}")
    placement = {}
    if shard is not None or expert_parallel_size > 1:
        if shard is None:
            owned = linear_expert_partition(model.num_experts, expert_parallel_size, expert_rank)
        else:
            if shard.owner != expert_rank or len(shard.participants) != expert_parallel_size:
                raise ValueError("expert ownership disagrees with the compiled weight shards")
            owned = shard.layout.expert_ids
        # The frame may share one immutable histogram across multiple layers.
        # An invocation ID or a provenance record always belongs to its own layer.
        key = id(counts), expert_parallel_size, expert_rank, owned
        if local_projections is not None and key in local_projections:
            local_counts = local_projections[key][1]
        else:
            projected = [0] * len(counts)
            for expert in owned:
                projected[expert] = counts[expert]
            local_counts = tuple(projected)
            if local_projections is not None and type(counts) is tuple:
                local_projections[key] = counts, local_counts
        placement = {"expert_rank": expert_rank, "owned_experts": owned,
            "local_tokens_per_expert": local_counts}
    return {"tokens_per_expert": counts, **placement, "moe_invocation_id": invocation_id,
        "routing_provenance": resolution.routing_provenance}


# Compilation declares both route ports together. Neither routing histograms
# nor invocation IDs exist until the scheduler supplies a concrete step.
_UNBOUND_ROUTE = object()


class SymbolicUnquantizedExperts(SymbolicOperator):
    """Shared BF16 expert boundary with an explicit histogram and TP shard."""

    def __init__(self, trace, name, pool_name, model, *, tp_size, resolution, invocation_id, model_execution_version,
                 expert_parallel_size=1, expert_rank=0, inplace=False, routing_weight_dtype="fp32",
                 source_valid_tokens=None, shard=None):
        super().__init__(trace, name, pool_name)
        if (model.compute_dtype != "bf16" or model.weight_dtype != "bf16"
                or type(tp_size) is not int or tp_size < 1
                or type(expert_parallel_size) is not int or expert_parallel_size < 1
                or (shard is None and expert_parallel_size > 1 and expert_parallel_size != tp_size)
                or (shard is None and model.moe_intermediate_size * expert_parallel_size % tp_size)
                or type(expert_rank) is not int or not 0 <= expert_rank < expert_parallel_size
                or type(inplace) is not bool
                or routing_weight_dtype not in ("bf16", "fp32")):
            raise ValueError("unquantized experts require BF16 TP shards and explicit normalized routing")
        if model_execution_version not in ("vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_30_0"):
            raise ValueError("unquantized expert parameter source requires its execution version")
        self.model_execution_version = model_execution_version
        if model_execution_version != "vllm_0_30_0" and model.num_experts % expert_parallel_size:
            raise NotImplementedError(f"{model_execution_version} requires evenly partitioned expert storage")
        self.model, self.tp_size = model, tp_size
        self.ep_size, self.ep_rank = expert_parallel_size, expert_rank
        self.shard = shard
        self.intermediate = model.moe_intermediate_size * self.ep_size // tp_size if shard is None else shard.intermediate
        self.inplace = inplace
        self.routing_weight_dtype = routing_weight_dtype
        if resolution is _UNBOUND_ROUTE and invocation_id is _UNBOUND_ROUTE and source_valid_tokens is None:
            self.resolution = self.invocation_id = _UNBOUND_ROUTE
            self.source_valid_tokens = None
        else:
            self.bind_route(resolution, invocation_id, source_valid_tokens)

    def bind_route(self, resolution, invocation_id, source_valid_tokens):
        from .runtime_inputs import ExpertRoutingResolution
        if not isinstance(resolution, ExpertRoutingResolution):
            raise ValueError("unquantized experts require BF16 TP shards and explicit normalized routing")
        if source_valid_tokens is not None and (
                type(source_valid_tokens) is not int or source_valid_tokens <= 0
                or self.model_execution_version != "vllm_0_30_0" or self.ep_size != 2
                or self.routing_weight_dtype != "fp32"):
            raise ValueError("masked expert routing requires the vLLM 0.30 BF16 EP2 source")
        self.resolution, self.invocation_id = resolution, invocation_id
        self.source_valid_tokens = source_valid_tokens

    def __call__(self, x, weights, ids):
        model, rows = self.model, x.shape[0]
        if (x.shape != (rows, model.hidden_size) or x.dtype != "bf16"
                or weights.shape != (rows, model.num_experts_per_tok) or weights.dtype != self.routing_weight_dtype
                or ids.shape != weights.shape or ids.dtype != "int32"):
            raise ValueError("unquantized experts require BF16 inputs, source-typed routing weights and INT32 IDs")
        routed_tokens = rows if self.source_valid_tokens is None else self.source_valid_tokens
        if self.source_valid_tokens is not None and routed_tokens >= rows:
            raise ValueError("masked expert routing requires trailing graph padding")
        if self.trace._sequence_ports is not None and self.resolution is _UNBOUND_ROUTE:
            layer = int(self.invocation_id.rsplit(":", 2)[1].removeprefix("layer-"))
            dynamic = {"tokens_per_expert": _UNBOUND_ROUTE, "moe_invocation_id": self.invocation_id,
                "routing_provenance": {"layer_index": layer}}
            if self.ep_size > 1:
                dynamic.update(expert_rank=self.ep_rank, local_tokens_per_expert=_UNBOUND_ROUTE,
                    owned_experts=linear_expert_partition(model.num_experts, self.ep_size, self.ep_rank))
        else:
            dynamic = unquantized_expert_source_metadata(model, self.resolution, self.invocation_id,
                rows=routed_tokens, expert_parallel_size=self.ep_size, expert_rank=self.ep_rank, shard=self.shard)
        if self.source_valid_tokens is not None:
            dynamic["source_valid_tokens"] = routed_tokens
        node = self.node(OperatorType.FUSED_MOE, {"tokens": rows, "experts": model.num_experts,
            "topk": model.num_experts_per_tok, "hidden": model.hidden_size,
            "intermediate": self.intermediate}, "bf16", "full", {
                "source_component": "symbolic_unquantized_experts", **dynamic,
                "expert_parallel_size": self.ep_size, "expert_placement_strategy": "linear",
                "routing_weight_dtype": self.routing_weight_dtype,
                "model_execution_version": self.model_execution_version,
                "memory_input_roles": ("hidden_states", "routing_weights", "expert_ids", "w13_weight", "w2_weight"),
                "memory_output_roles": ("output",),
                "expert_parameter_layout": "unquantized_checkpoint_expert_major_nk",
                "symbolic_workspace_complete": False})
        # UnquantizedFusedMoEMethod.create_weights declares these persistent
        # public parameters. A backend-formatted representation is a separate
        # callee fact; this trace does not infer one or invent its workspace.
        local_experts = len(dynamic["owned_experts"]) if self.ep_size > 1 else model.num_experts
        if not local_experts:
            node = node.with_attributes({**node.attributes,
                "memory_input_roles": ("hidden_states", "routing_weights", "expert_ids"),
                "symbolic_zero_extent_parameter_roles": ("w13_weight", "w2_weight")})
            return self.trace.call(node, (x, weights, ids), shape=x.shape, dtype=x.dtype)
        intermediate = self.intermediate
        parameters = (
            self.trace.parameter_view(self.name + ":w13_weight",
                (local_experts, 2 * intermediate, model.hidden_size), "bf16"),
            self.trace.parameter_view(self.name + ":w2_weight",
                (local_experts, model.hidden_size, intermediate), "bf16"))
        return self.trace.call(node, (x, weights, ids), shape=x.shape, dtype=x.dtype,
            out=x if self.inplace else None, parameters=parameters)


class SymbolicGroupedRouting(SymbolicOperator):
    """Declared GLM/Kimi grouped top-k, without evaluating score values.

    Gate logits retain their BF16/FP32 source type; correction bias and
    output weights are FP32, and exported expert IDs are INT32.
    The explicit useful-math program prices arithmetic/public payload only.
    Complete native selection, finite-precision equivalence and actual
    expert IDs are not inferred here.
    """

    def __init__(self, trace, name, pool_name, model, *, apply_routed_scale_to_output=False):
        super().__init__(trace, name, pool_name)
        if (model.model_type not in ("glm_moe_dsa", "kimi_k2") or model.target_semantics is None
                or type(apply_routed_scale_to_output) is not bool
                or apply_routed_scale_to_output != (model.model_type == "kimi_k2")):
            raise NotImplementedError("symbolic grouped routing requires its GLM/Kimi scale-placement source branch")
        self.model = model
        self.variant = "kimi_moe_route" if model.model_type == "kimi_k2" else "dsv32_moe_route"
        self.logits_dtype = model.target_semantics.moe_router_dtype
        self.scale = 1.0 if apply_routed_scale_to_output else model.routed_scaling_factor
        self.bind_parameters()

    def bind_parameters(self):
        self.bias = self.trace.tensor(self.name + ":correction-bias", (self.model.num_experts,), "fp32", persistent=True)

    def __call__(self, hidden_states, logits):
        model, rows = self.model, hidden_states.shape[0]
        if (hidden_states.shape != (rows, model.hidden_size) or hidden_states.dtype != "bf16"
                or logits.shape != (rows, model.num_experts) or logits.dtype != self.logits_dtype):
            raise ValueError("grouped routing requires BF16 hidden rows and checkpoint/source gate logits")
        semantics = model.target_semantics
        node = self.node(OperatorType.VECTOR, {"elements": rows * model.num_experts,
            "rows": rows, "experts": model.num_experts, "topk": model.num_experts_per_tok}, self.logits_dtype, self.variant, {
                "source_component": "vllm_0_30_symbolic_grouped_routing", "expert_id_selection": "score_topk",
                "routed_scaling_factor": self.scale, "score_function": semantics.moe_score_function,
                "expert_group_count": semantics.moe_group_count, "topk_group_count": semantics.moe_topk_group_count,
                "normalize_topk_probability": semantics.moe_normalize_topk_probability,
                "mathematical_program": "biased_sigmoid_topk_flops_bytes_v1"})
        return self.trace.call_outputs(node, (logits, self.bias), outputs=(
            ("topk_weights", (rows, model.num_experts_per_tok), "fp32"),
            ("topk_ids", (rows, model.num_experts_per_tok), "int32")))


def triton_assignment_shapes(model, rows):
    """vLLM 0.30 _prepare_expert_assignment, untuned H200 refined FP8 grids."""
    routes, experts = rows * model.num_experts_per_tok, model.num_experts
    yield "post-padded", (1,), "int32"
    if routes * 4 > experts:
        tile = 16 if rows <= 64 else 64
        capacity = min(routes * tile, routes + experts * (tile - 1))
        yield "sorted-ids", (capacity,), "int32"
        yield "block-experts", (-(-capacity // tile),), "int32"


class SymbolicRoutedExperts(SymbolicOperator):
    """Rank-local modular experts with a declared global route histogram.

    The public input/output storage and existing canonical expert recipe are
    reused. Unknown modular/callee workspaces are not replaced with zeros.
    """

    def __init__(self, trace, name, pool_name, model, *, layer_index, tp_size, resolution, invocation_id, routing_source_stage,
                 expert_parallel_size=1, expert_rank=0, pcp_source=False, expert_tp_size=None, refined_block=None):
        super().__init__(trace, name, pool_name)
        stage = {"glm_moe_dsa": "dsv32_moe_route", "kimi_k2": "kimi_moe_route"}
        if (model.model_type not in stage or model.compute_dtype != "bf16" or type(tp_size) is not int
                or tp_size <= 0 or (expert_parallel_size == 1 and model.moe_intermediate_size % tp_size)
                or routing_source_stage != stage[model.model_type]):
            raise NotImplementedError("symbolic grouped experts require BF16-compute TP shards and explicit grouped routing")
        expert_tp = (tp_size if expert_parallel_size == 1 else 1) if expert_tp_size is None else expert_tp_size
        if (type(expert_tp) is not int or expert_tp < 1 or tp_size % expert_tp
                or model.moe_intermediate_size % expert_tp):
            raise ValueError("expert tensor shards must preserve the exact checkpoint quantization groups")
        ordinary = type(layer_index) is int and 0 <= layer_index < model.num_hidden_layers and model.layer_uses_moe(layer_index)
        appended_glm = (type(layer_index) is int and layer_index == model.num_hidden_layers
            and model.model_type == "glm_moe_dsa" and model.mtp_architecture == "glm_moe_dsa_mtp"
            and model.num_mtp_layers == 1 and model.mtp_layer_uses_moe(0))
        if not ordinary and not appended_glm:
            raise ValueError("symbolic experts require an accurate checkpoint MoE layer")
        if type(pcp_source) is not bool or (pcp_source and model.model_type != "glm_moe_dsa"):
            raise ValueError("PCP routed expert source requires an explicit GLM source")
        if (type(expert_parallel_size) is not int or type(expert_rank) is not int
                or expert_parallel_size < 1 or not 0 <= expert_rank < expert_parallel_size):
            raise ValueError("symbolic routed experts require a valid linear owner")
        if resolution is _UNBOUND_ROUTE and invocation_id is _UNBOUND_ROUTE:
            self.resolution = self.invocation_id = _UNBOUND_ROUTE
        else:
            self.bind_route(resolution, invocation_id)
        self.model, self.tp_size = model, tp_size
        self.expert_tp_size = expert_tp
        self.expert_parallel_size, self.expert_rank = expert_parallel_size, expert_rank
        root = "language_model.model" if model.model_type == "kimi_k2" else "model"
        self.weight_dtype = model.weight_dtype_for_module(f"{root}.layers.{layer_index}.mlp.experts.0.gate_proj", "Linear")
        if self.weight_dtype not in ("bf16", "fp8", "int4"):
            raise NotImplementedError("symbolic experts require BF16, FP8 or INT4 checkpoint storage")
        group = {"bf16": 1, "fp8": 128, "int4": model.weight_group_size}[self.weight_dtype]
        self.refined_block = refined_block
        if refined_block is not None:
            from .model_config import glm_fp8_expert_block
            if (not ordinary or self.weight_dtype != "fp8" or expert_parallel_size != 1
                    or expert_tp != tp_size or pcp_source or type(refined_block) is not int
                    or refined_block >= 128 or refined_block != glm_fp8_expert_block(model, expert_tp)):
                raise ValueError("refined FP8 scales require the exact GLM routed TP shard")
            group = refined_block
        if model.moe_intermediate_size // expert_tp % group:
            raise ValueError("expert tensor shards must preserve the exact checkpoint quantization groups")
        self.group_size = model.weight_group_size if self.weight_dtype == "int4" else 0
        self.routing_source_stage = routing_source_stage
        from .expert_execution import expert_frame
        frame = expert_frame()
        if frame is None:
            self.owned_experts = linear_expert_partition(model.num_experts, expert_parallel_size, expert_rank)
        else:
            shard = frame.shard(trace, resolution)
            self.invocation_id = resolution.routing_provenance["moe_invocation_id"]
            self.expert_parallel_size, self.expert_rank = len(shard.participants), shard.owner
            self.owned_experts = shard.layout.expert_ids
            self.expert_tp_size = shard.layout.expert_tensor_degree
            if self.weight_dtype == "fp8" and shard.intermediate % group:
                raise ValueError("expert shard splits an FP8 scale block")
            if refined_block is not None and (not shard.dispatch or self.expert_tp_size != expert_tp
                    or self.expert_parallel_size != 1):
                raise ValueError("refined FP8 grid disagrees with the dispatched expert shard")

    def bind_route(self, resolution, invocation_id):
        from .runtime_inputs import ExpertRoutingResolution
        if self.trace._sequence_ports is not None and resolution is _UNBOUND_ROUTE:
            self.resolution, self.invocation_id = resolution, invocation_id
            return
        if not isinstance(resolution, ExpertRoutingResolution) or not isinstance(invocation_id, str) or not invocation_id:
            raise ValueError("symbolic grouped experts require explicit normalized routing and invocation identity")
        self.resolution, self.invocation_id = resolution, invocation_id

    def routing_metadata(self, rows):
        """Current physical routing fields, also consumed by source binding."""
        fields = self.routing_fields(self.model, rows, self.resolution, self.invocation_id, self.owned_experts)
        return {**fields, "routing_provenance": dict(fields["routing_provenance"])}

    @staticmethod
    def routing_fields(model, rows, resolution, invocation_id, owned_experts):
        """Project a current global route onto one recorded expert partition."""
        return SymbolicRoutedExperts._bound_routing_fields(
            model, rows, resolution, invocation_id, owned_experts, None)

    @staticmethod
    def _assignment_count(counts, projections):
        """Count a plain integer histogram once per binding, across all partitions."""
        if projections is None or type(counts) is not tuple:
            return sum(counts)
        # Partition projections use (identity, owned_experts) keys. Keep the
        # histogram alive with its total for the lifetime of this binding.
        key = id(counts)
        if key in projections:
            retained, total = projections[key]
            if retained is not counts:
                raise RuntimeError("source histogram identity changed within a binding")
            return total
        total = sum(counts)
        if _integer_elements(counts):
            projections[key] = counts, total
        return total

    @staticmethod
    def _bound_routing_fields(model, rows, resolution, invocation_id, owned_experts, projections, *, compact=False):
        """Share immutable local counts only within the current source binding."""
        counts = resolution.tokens_per_expert
        if len(counts) != model.num_experts or (
                SymbolicRoutedExperts._assignment_count(counts, projections) != rows * model.num_experts_per_tok):
            raise ValueError("expert histogram must conserve all token/top-k assignments")
        if compact:
            # V3 uses local expert indices. Global zero padding would
            # change the rank's launch inputs and its assignment ledger.
            local = tuple(counts[i] for i in owned_experts)
        elif (projections is not None and type(counts) is tuple and type(owned_experts) is tuple
                and len(owned_experts) < len(counts) and _integer_elements(owned_experts)):
            key = id(counts), owned_experts
            if key not in projections:
                projections[key] = counts, SymbolicRoutedExperts.local_counts(counts, owned_experts)
            local = projections[key][1]
        else:
            local = SymbolicRoutedExperts.local_counts(counts, owned_experts)
        return {"tokens_per_expert": counts, "local_tokens_per_expert": local,
            "moe_invocation_id": invocation_id, "routing_provenance": resolution.routing_provenance}

    @staticmethod
    def local_counts(counts, owned_experts):
        if len(owned_experts) == len(counts):
            return counts
        local = [0] * len(counts)
        for expert in owned_experts:
            local[expert] = counts[expert]
        return tuple(local)

    def __call__(self, x, weights, ids, *, scales=None, workspace=None, out=None):
        model, rows = self.model, x.shape[0]
        if out is not None and (self.weight_dtype != "fp8" or self.refined_block is not None
                or self.expert_parallel_size <= 1 or self.model.model_type != "glm_moe_dsa"
                or out.trace is not self.trace or out.view.allocation_id == x.view.allocation_id
                or out.shape != x.shape or out.dtype != x.dtype):
            raise ValueError("CUTLASS output must cover the full dispatched BF16 hidden rows")
        block = self.refined_block
        if block is None:
            if scales is not None or workspace is not None:
                raise ValueError("only refined GLM experts consume dispatched FP8 scales")
        elif (scales is None or scales.dtype != "fp32" or scales.shape != (rows, model.hidden_size // block)
                or not isinstance(workspace, ForwardWorkspace) or workspace.trace is not self.trace):
            raise ValueError("refined GLM experts require FP32 row scales and a rank-local workspace")
        if (x.shape != (rows, model.hidden_size) or x.dtype != ("fp8" if block else "bf16")
                or weights.shape != (rows, model.num_experts_per_tok) or weights.dtype != "fp32"
                or ids.shape != weights.shape or ids.dtype != "int32"):
            raise ValueError("modular experts require the declared hidden dtype, FP32 weights and INT32 IDs")
        routing = ({"tokens_per_expert": _UNBOUND_ROUTE, "local_tokens_per_expert": _UNBOUND_ROUTE,
            "moe_invocation_id": self.invocation_id, "routing_provenance": _UNBOUND_ROUTE}
            if self.trace._sequence_ports is not None and self.resolution is _UNBOUND_ROUTE
            else self.routing_metadata(rows))
        node = self.node(OperatorType.FUSED_MOE, {"tokens": rows, "experts": model.num_experts,
            "topk": model.num_experts_per_tok, "hidden": model.hidden_size,
            "intermediate": model.moe_intermediate_size // self.expert_tp_size}, "bf16", "full", {
                "source_component": "symbolic_grouped_routed_experts", "expert_parallel_size": self.expert_parallel_size, "expert_rank": self.expert_rank,
                "owned_experts": self.owned_experts, **routing, "expert_placement_strategy": "linear",
                "output_is_reduced": False,
                "routed_scaling_factor": 1.0 if model.model_type == "kimi_k2" else model.routed_scaling_factor,
                "routed_weight_dtype": self.weight_dtype,
                "checkpoint_weight_dtype": self.weight_dtype,
                "weight_group_size": self.group_size, "routing_source_stage": self.routing_source_stage,
                "symbolic_workspace_complete": False})
        if not self.owned_experts and self.weight_dtype == "bf16":
            # Only the unquantized source declares these public parameter roles.
            node = node.with_attributes({**node.attributes,
                "model_execution_version": "vllm_0_30_0",
                "memory_input_roles": ("hidden_states", "routing_weights", "expert_ids"),
                "memory_output_roles": ("output",),
                "expert_parameter_layout": "unquantized_checkpoint_expert_major_nk",
                "symbolic_zero_extent_parameter_roles": ("w13_weight", "w2_weight")})
        if block is not None:
            # TritonExperts.apply: workspace13 aliases the fused output.
            # Non-128 blocks keep the BF16 SiLU result and quantize separately.
            from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import glm_fp8_workspace_elements
            routes = rows * model.num_experts_per_tok
            width = model.moe_intermediate_size // self.expert_tp_size
            first, second = glm_fp8_workspace_elements(rows, routes, model.hidden_size, width)
            common, _ = workspace.get_simultaneous(((first,), "bf16"), ((second,), "bf16"))
            out = common.narrow(0, 0, rows * model.hidden_size).view_as_shape(*x.shape)
            scratch = [self.trace.tensor(self.trace.unique_name(self.name + ":" + role), shape, dtype)
                for role, shape, dtype in (*triton_assignment_shapes(model, rows),
                    ("activated-fp8", (routes, width), "fp8"),
                    ("activated-scales", (routes, width // block), "fp32"))]
            result = self.trace.call(node, (x, weights, ids, scales), shape=x.shape, dtype="bf16", out=out)
            del scratch
            return result
        return self.trace.call(node, (x, weights, ids), shape=x.shape, dtype=x.dtype, out=out)


def _v4_source_block_geometry(model, tp_size, *, expert_parallel):
    """Low-level shared blocks admit the separate, validated draft geometry."""
    from .model_config import ModelConfig
    if not isinstance(model, ModelConfig):
        return False
    if model.is_dspark_draft:
        from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_config import ParallelConfig
        from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import validate_dspark_parallelism
        # Shared/insert callers ask about full-expert geometry even for TP1;
        # the enclosing standalone entry separately validates its actual EP flag.
        validate_dspark_parallelism(model, ParallelConfig(tensor_parallel_size=tp_size,
            enable_expert_parallel=expert_parallel and tp_size > 1))
        return True
    return is_deepseek_v4_parallel_model_scope(model, tp_size, 1, expert_parallel=expert_parallel)


class SymbolicV4Routing(SymbolicOperator):
    """Pure-text modular top6 source; no logits or hash table are evaluated."""

    def __init__(self, trace, name, pool_name, model, *, layer_index, valid_rows=None, nextn_tail=False,
                 nextn_sequence_parallel=False):
        super().__init__(trace, name, pool_name)
        if model.model_type not in ("deepseek_v4", "deepseek_v41") or model.num_experts_per_tok != 6:
            raise NotImplementedError("symbolic V4 routing requires the checkpoint pure-text top6 source")
        layers = model.dspark_layer_indices if model.is_dspark_draft else range(model.num_hidden_layers)
        if type(nextn_tail) is not bool:
            raise TypeError("V4 NextN routing scope must be explicit")
        tail = (nextn_tail and not model.is_dspark_draft and model.num_mtp_layers == 1
            and layer_index == model.num_hidden_layers)
        if type(layer_index) is not int or (layer_index not in layers and not tail) or nextn_tail and not tail:
            raise ValueError("symbolic routing layer must belong to its actual target or draft model")
        if type(nextn_sequence_parallel) is not bool or nextn_sequence_parallel and not tail:
            raise ValueError("unsharded routing IDs require the sequence-parallel V4 NextN tail")
        self.model, self.layer_index = model, layer_index
        self.nextn_sequence_parallel = nextn_sequence_parallel
        if valid_rows is not None and (type(valid_rows) is not int or valid_rows < 0 or layer_index >= model.num_hash_layers):
            raise ValueError("V4 padding-mask source is restricted to hash routing with an explicit valid-row prefix")
        self.valid_rows = valid_rows

    def __call__(self, hidden_states, router_logits, input_ids):
        model, rows = self.model, hidden_states.shape[0]
        for tensor in (hidden_states, router_logits):
            self.trace._check_tensor(tensor)
        if input_ids is not None:
            self.trace._check_tensor(input_ids)
        # NextN keeps its full token ID buffer. Its late score-routed layer
        # consumes only logits, unlike the target's early hash-routed layers.
        if (hidden_states.shape != (rows, model.hidden_size) or hidden_states.dtype != "bf16"
                or router_logits.shape != (rows, model.num_experts) or router_logits.dtype != "fp32"
                or input_ids is None or input_ids.dtype != "int32" or len(input_ids.shape) != 1
                or (input_ids.shape[0] < rows if self.nextn_sequence_parallel else input_ids.shape != (rows,))):
            raise ValueError("V4 modular routing requires BF16 hidden, FP32 logits and INT32 token IDs")
        hashed = self.layer_index < model.num_hash_layers
        padding = None
        if self.valid_rows is not None:
            if self.valid_rows > rows:
                raise ValueError("V4 valid routing rows cannot exceed the physical SP shard")
            padding = self.trace.tensor(self.trace.unique_name(self.name + ":padding-mask"), (rows,), "bool")
        node = self.node(OperatorType.VECTOR, {"elements": rows * model.num_experts,
            "rows": rows, "experts": model.num_experts, "topk": 6}, "fp32", "dsv4_moe_route", {
                "source_component": "vllm_0_30_symbolic_v4_routing",
                "expert_id_selection": "hash_table" if hashed else "score_topk",
                "routed_scaling_factor": model.routed_scaling_factor,
                **({"symbolic_padding_valid_prefix": self.valid_rows,
                    "source_padding_expert_ids": -1, "source_padding_weights": 0} if padding is not None else {}),
                "routing_source": "vllm_0_30_cuda_hash_top6_pure_text" if hashed else "vllm_0_30_triton_top6_pure_text"})
        inputs = (router_logits, input_ids) if hashed else (router_logits,)
        if padding is not None:
            inputs += (padding,)
        return self.trace.call_outputs(node, inputs, outputs=(
            ("topk_weights", (rows, 6), "fp32"), ("topk_ids", (rows, 6), "int32")),
            workspace=(("token_expert_indices", (rows, 6), "int32"),) if hashed else ())


class _DSAOperator(SymbolicOperator):
    """A declared attention instruction with run-local, validated tensor ports."""

    def __init__(self, trace, name, pool_name, model, **ports):
        self._declare(trace, name, pool_name, model)
        self.bind(**ports)

    @classmethod
    def declare(cls, trace, name, pool_name, model):
        instruction = cls.__new__(cls)
        instruction._declare(trace, name, pool_name, model)
        return instruction

    def _declare(self, trace, name, pool_name, model):
        super().__init__(trace, name, pool_name)
        self.model = model

    def release(self):
        for name in tuple(vars(self)):
            if name not in ("trace", "name", "pool_name", "model"):
                delattr(self, name)


class SymbolicDSANormRope(_DSAOperator):
    """V32 common/kernels.py fused_norm_rope, BF16 MLA/FP8 index cache.

    Caller-allocated latent/rope outputs remain live even in decode. The
    shared-indexer branch neither clears nor overwrites the shared top-k.
    Metadata/cache slots are declared valid; no physical pages are invented.
    """

    def bind(self, *, has_indexer, cache, index_cache,
                 topk_buffer, rotary_cache, index_rotary_cache, slot_mapping, outputs_only=False, no_metadata=False,
                 valid_cache_rows=None):
        trace, model = self.trace, self.model
        if model.model_type != "glm_moe_dsa" or type(has_indexer) is not bool:
            raise NotImplementedError("symbolic DSA fused norm requires GLM and an explicit indexer branch")
        if type(outputs_only) is not bool:
            raise TypeError("DSA outputs-only mode must be an explicit boolean")
        if type(no_metadata) is not bool or no_metadata and not outputs_only:
            raise ValueError("DSA metadata=None must explicitly omit all cache and slot pointers")
        self.no_metadata = no_metadata
        if valid_cache_rows is not None and (outputs_only or type(valid_cache_rows) is not int
                or slot_mapping is None or not 0 <= valid_cache_rows < slot_mapping.shape[0]):
            raise ValueError("DSA padded cache requires an explicit nonempty slot prefix")
        self.valid_cache_rows = valid_cache_rows
        if outputs_only and any(value is not None for value in (cache, index_cache, slot_mapping)):
            raise ValueError("PCP norm outputs-only branch must not receive cache or slot pointers")
        if not outputs_only and has_indexer != (index_cache is not None):
            raise ValueError("DSA full indexer requires its cache and shared layers must not insert into it")
        for tensor in (topk_buffer, rotary_cache, index_rotary_cache, *((cache, slot_mapping) if not outputs_only else ())):
            trace._check_tensor(tensor)
        if ((not outputs_only and (len(cache.shape) != 2 or (cache.dtype, cache.shape[-1]) not in (
                    ("bf16", model.kv_lora_rank + model.qk_rope_head_dim), ("uint8", 656))
                or len(slot_mapping.shape) != 1 or slot_mapping.dtype != "int64"))
                or len(topk_buffer.shape) != 2 or topk_buffer.dtype != "int32"
                or topk_buffer.shape[-1] != model.index_topk
                or any(len(table.shape) != 2 or table.dtype != "bf16"
                    or table.shape[-1] != model.qk_rope_head_dim for table in (rotary_cache, index_rotary_cache))):
            raise ValueError("DSA fused norm requires typed MLA cache, top-k, RoPE and slot metadata")
        if index_cache is not None:
            trace._check_tensor(index_cache)
            if (len(index_cache.shape) != 2 or index_cache.dtype != "uint8"
                    or index_cache.shape[-1] != model.index_head_dim + model.index_head_dim // 128 * 4):
                raise ValueError("DSA index cache requires FP8 values and per-group FP32 scale backing")
        self.model, self.has_indexer = model, has_indexer
        self.outputs_only = outputs_only
        self.cache, self.index_cache, self.topk_buffer = cache, index_cache, topk_buffer
        self.rotary_cache, self.index_rotary_cache, self.slot_mapping = rotary_cache, index_rotary_cache, slot_mapping

    def __call__(self, positions, q_c, kv_c, k_pe, index_k, *, kv_c_out, k_pe_out, index_k_out=None):
        model, rows = self.model, positions.shape[0]
        if ((q_c.shape, kv_c.shape, k_pe.shape) != ((rows, model.q_lora_rank),
                (rows, model.kv_lora_rank), (rows, model.qk_rope_head_dim))
                or any(x.dtype != "bf16" for x in (q_c, kv_c, k_pe, kv_c_out, k_pe_out))
                or kv_c_out.shape != kv_c.shape or k_pe_out.shape != k_pe.shape
                or positions.dtype != "int64" or (not self.outputs_only and self.slot_mapping.shape != (rows,))
                or type(rows) is not _SourceAxis and self.topk_buffer.shape[0] < rows):
            raise ValueError("DSA fused norm inputs/outputs disagree with the declared BF16 source")
        inputs = (positions, q_c, kv_c, k_pe, self.rotary_cache, *((self.slot_mapping,) if not self.outputs_only else ()))
        writes = (kv_c_out, k_pe_out, *((self.cache,) if not self.outputs_only else ()))
        if self.has_indexer:
            if index_k is None or index_k.shape != (rows, model.index_head_dim) or index_k.dtype != "bf16":
                raise ValueError("DSA full indexer requires BF16 index K")
            inputs += (index_k, self.index_rotary_cache)
            if self.outputs_only:
                if self.no_metadata and index_k_out is not None:
                    raise ValueError("CP1 metadata=None norm cannot invent a PCP index-K output")
                if not self.no_metadata and (index_k_out is None or index_k_out.shape != index_k.shape or index_k_out.dtype != "bf16"):
                    raise ValueError("PCP indexer normalization requires its real BF16 gathered-key output")
                writes += ((self.topk_buffer.narrow(0, 0, rows),) if self.no_metadata else (index_k_out, self.topk_buffer))
            else:
                if index_k_out is not None:
                    raise ValueError("cache-writing norm cannot invent a separate index-K output")
                writes += (self.index_cache, self.topk_buffer)
        elif index_k is not None:
            raise ValueError("shared DSA layer must not run indexer K norm/cache insertion")
        elif index_k_out is not None:
            raise ValueError("shared DSA layer must not invent an index-K output")
        node = self.node(OperatorType.VECTOR, {"rows": rows, "q_hidden": model.q_lora_rank,
            "kv_hidden": model.kv_lora_rank, "rope_dim": model.qk_rope_head_dim,
            "index_dim": model.index_head_dim, "topk": model.index_topk, "dtype_bytes": 2,
            "position_bytes": 8, "slot_bytes": 8, "rope_cache_bytes": 2, "index_affine_bytes": 4},
            "bf16", "dsv32_fused_norm_rope", {
                "source_component": "vllm_0_30_symbolic_dsa", "has_indexer": self.has_indexer,
                "index_rope_interleave": model.target_semantics.indexer_rope_layout == "interleaved",
                "mla_cache_dtype": "fp8_ds_mla" if self.cache is not None and self.cache.dtype == "uint8" else "bf16", "cache_slot_scope": (
                    "no_metadata_no_cache_slots" if self.no_metadata else
                    "outputs_only_no_cache_slots" if self.outputs_only else "all_rows_valid_slots_projection"),
                **({"valid_cache_rows": self.valid_cache_rows} if self.valid_cache_rows is not None else {}),
                **({"source_no_attention_metadata": True, "index_k_output_present": False,
                    "topk_active_fill": -1 if self.has_indexer else None} if self.no_metadata else {})})
        return self.trace.call(node, inputs, shape=q_c.shape, dtype="bf16", writes=writes)


class SymbolicDSAQuery(_DSAOperator):
    """V32 fused_q with BF16 unquantized MQA and FP8 indexer outputs.

    Even the shared branch allocates its two tiny dummy-shaped outputs, as
    the wrapper does before HAS_INDEXER skips all corresponding payload work.
    """

    def bind(self, *, has_indexer, rotary_cache,
                 index_rotary_cache, dummy_index_q, dummy_index_weights):
        trace, model = self.trace, self.model
        if model.model_type != "glm_moe_dsa" or type(has_indexer) is not bool:
            raise NotImplementedError("symbolic DSA query requires GLM and an explicit indexer branch")
        for tensor in (rotary_cache, index_rotary_cache, dummy_index_q, dummy_index_weights):
            trace._check_tensor(tensor)
        if (dummy_index_q.shape != (1, 1, 1) or dummy_index_q.dtype != "bf16"
                or dummy_index_weights.shape != (1, 1) or dummy_index_weights.dtype != "fp32"):
            raise ValueError("shared DSA query requires the typed cached source dummy shapes")
        self.model, self.has_indexer = model, has_indexer
        self.rotary_cache, self.index_rotary_cache = rotary_cache, index_rotary_cache
        self.dummy_index_q, self.dummy_index_weights = dummy_index_q, dummy_index_weights

    def __call__(self, positions, q_pe, ql_nope, index_q, index_weights):
        for tensor in (positions, q_pe, ql_nope):
            self.trace._check_tensor(tensor)
        model, (rows, heads, rope) = self.model, q_pe.shape
        if (q_pe.dtype != "bf16" or rope != model.qk_rope_head_dim
                or ql_nope.shape != (rows, heads, model.kv_lora_rank) or ql_nope.dtype != "bf16"
                or positions.shape != (rows,) or positions.dtype != "int64"):
            raise ValueError("DSA fused query requires the unquantized BF16 MQA source")
        inputs = (positions, q_pe, self.rotary_cache)
        if self.has_indexer:
            if (index_q is None or index_weights is None
                    or index_q.shape != (rows, model.index_n_heads, model.index_head_dim)
                    or index_weights.shape != (rows, model.index_n_heads)
                    or index_q.dtype != "bf16" or index_weights.dtype != "bf16"):
                raise ValueError("DSA full indexer requires BF16 Q and weights")
            inputs += (index_q, index_weights, self.index_rotary_cache)
        elif index_q is not None or index_weights is not None:
            raise ValueError("shared DSA query must not evaluate an indexer")
        else:
            index_q, index_weights = self.dummy_index_q, self.dummy_index_weights
        node = self.node(OperatorType.VECTOR, {"rows": rows, "q_heads": heads, "rope_dim": rope,
            "index_heads": model.index_n_heads, "index_dim": model.index_head_dim,
            "dtype_bytes": 2, "position_bytes": 8, "rope_cache_bytes": 2,
            "index_weight_bytes": 2, "q_scale_bytes": 4}, "bf16", "dsv32_fused_q", {
                "source_component": "vllm_0_30_symbolic_dsa", "has_indexer": self.has_indexer,
                "index_rope_interleave": model.target_semantics.indexer_rope_layout == "interleaved",
                "quantize_mqa": False})
        # ql_nope is passed to the source wrapper but not read without MQA
        # quantization. Keep its ready-order as a control, not a payload read.
        if not self.has_indexer:
            mqa_q = self.trace.tensor(node.node_id + ":mqa_q", q_pe.shape, "bf16")
            index_fp8 = self.trace.tensor(node.node_id + ":index_q_fp8", index_q.shape, "fp8")
            weights_fp32 = self.trace.tensor(node.node_id + ":index_weights_out", index_weights.shape, "fp32")
            self.trace.call(node, inputs, shape=mqa_q.shape, dtype=mqa_q.dtype, out=mqa_q, controls=(ql_nope,))
            return index_fp8, weights_fp32, mqa_q
        mqa_q, index_fp8, weights_fp32 = self.trace.call_outputs(node, inputs, outputs=(
            ("mqa_q", q_pe.shape, "bf16"), ("index_q_fp8", index_q.shape, "fp8"),
            ("index_weights_out", index_weights.shape, "fp32")), controls=(ql_nope,))
        return index_fp8, weights_fp32, mqa_q


@dataclass(frozen=True, slots=True)
class _DSASequence:
    """Open sequence ports for one launch of an eager sparse attention body."""

    phase: str
    rows: int | _SourceAxis
    batch: int | _SourceAxis
    speculative: bool
    stage: int = -1
    rejection: bool = False

    def draft(self, index):
        if index == 0:
            return replace(self, stage=0)
        return _DSASequence("decode", self.batch, self.batch, False, index)

    def port(self, name):
        return _SourceAxis(f"{self.stage}:{name}")


def _dsa_source_phase(q_lens, kv_lens, phases, prefill_source, num_speculative_tokens=0,
                      *, flattened_decode=False):
    if type(num_speculative_tokens) is not int or num_speculative_tokens < 0:
        raise NotImplementedError("DSA source requires an explicit nonnegative integer speculation depth")
    threshold = num_speculative_tokens + 1
    if (not isinstance(q_lens, tuple) or not q_lens or not isinstance(kv_lens, tuple)
            or not isinstance(phases, tuple) or not len(q_lens) == len(kv_lens) == len(phases)
            or any(type(q) is not int or type(kv) is not int or not 0 < q <= kv
                for q, kv in zip(q_lens, kv_lens))
            or any(p not in ("decode", "prefill") or (p == "decode" and q > threshold)
                or (num_speculative_tokens > 0 and p == "prefill" and q <= threshold
                    and not any(previous > threshold for previous in q_lens[:index]))
                for index, (p, q) in enumerate(zip(phases, q_lens)))
            or phases != tuple(sorted(phases))):
        raise ValueError("DSA source requires valid request lengths and decode-prefix attention order")
    if prefill_source not in (None, "force_sparse_mqa", "dense_mha_fresh"):
        raise NotImplementedError("unknown DSA prefill attention source")
    decode_lengths = tuple(q for q, phase in zip(q_lens, phases) if phase == "decode")
    if num_speculative_tokens > 0 and len(set(decode_lengths)) > 1 and not flattened_decode:
        raise NotImplementedError("DSA speculative mathematical source requires uniform decode query lengths")
    if prefill_source == "dense_mha_fresh" and ("prefill" not in phases
            or any(q != kv for q, kv, phase in zip(q_lens, kv_lens, phases, strict=True) if phase == "prefill")):
        raise NotImplementedError("dense MHA source requires fresh prefill rows and an optional decode prefix")
    if "prefill" in phases and prefill_source not in ("force_sparse_mqa", "dense_mha_fresh"):
        raise NotImplementedError("DSA all-decode source needs explicit force_sparse_mqa for prefill/mixed")
    return "mixed" if len(set(phases)) == 2 else phases[0]


def _dsa_sm90_k5_flattening(model, num_speculative_tokens):
    # Pinned vLLM0.30 deep_gemm.native_next_n_supported on SM90 is {1,2,4}.
    # next_n=6 therefore always takes IndexerMetadataBuilder._use_flattening,
    # not pack_seq padding or a rectangular native six-query invocation.
    return (model.model_type == "glm_moe_dsa" and model.weight_dtype == "fp8"
        and num_speculative_tokens == 5)


def _dsa_flattened_decode_metadata(model, q_lens, kv_lens, phases, num_speculative_tokens,
                                   *, prepared_indexer=False):
    decode = tuple(q for q, phase in zip(q_lens, phases, strict=True) if phase == "decode")
    # vLLM 0.30 indexer._use_flattening checks the configured width.
    # For SM90 only 1, 2 and 4 can use native paged MQA. The sparse
    # attention itself still consumes the original packed query order.
    kimi_indexer = model.is_kimi_k31_pro and prepared_indexer
    if not decode or (max(decode) == 1 if prepared_indexer else len(set(decode)) == 1):
        return q_lens, kv_lens, phases, {}
    if not kimi_indexer and not _dsa_sm90_k5_flattening(model, num_speculative_tokens):
        raise NotImplementedError("DSA heterogeneous decode metadata requires the pinned SM90 FP8 K5 flattening source")
    # _prepare_decode_tensors repeats each real request's block-table row,
    # then expands seq_len-q + [1..q]. Q and top-k remain flat in the original
    # row order. This changes metadata, never the target/draft row extents,
    # cache arena, packing order, or output layout; no padded rows are made.
    queries, lengths, physical_phases = [], [], []
    for q, kv, phase in zip(q_lens, kv_lens, phases, strict=True):
        queries.extend((1,) * q if phase == "decode" else (q,))
        lengths.extend(range(kv - q + 1, kv + 1) if phase == "decode" else (kv,))
        physical_phases.extend((phase,) * q if phase == "decode" else (phase,))
    return tuple(queries), tuple(lengths), tuple(physical_phases), {
        "source_decode_metadata_program": ("vllm_0_30_sm90_k31_prepared_q1_decode" if kimi_indexer
            else "vllm_0_30_sm90_k5_prepared_q1_decode" if prepared_indexer
            else "vllm_0_30_sm90_k5_flattened_decode"),
        **({"source_configured_num_spec": num_speculative_tokens} if kimi_indexer else {}),
        "source_logical_q_lens": q_lens, "source_logical_kv_lens": kv_lens,
        "source_logical_request_phases": phases,
        "source_metadata_scope": "prepared per-query context/block-table inputs; metadata producer internals remain outside the existing DSA stage boundary"}


def _fp8_indexer_gather_workspace(trace, workspace, name, *, max_model_len, head_dim, compress_ratio):
    """Shared sparse_attn_indexer FP8 ports; only metadata is allocated.

    Both V32 and V4 use get_max_prefill_buffer_size(max_model_len); V4
    divides that constructor capacity by its compression ratio. The UINT8
    scale port is reinterpreted as FP32, retaining its arena and offset.
    Chunk accesses, score backing and selector scratch are separate facts.
    """
    capacity = max_model_len * 40 // compress_ratio
    specs = (((capacity, head_dim), "fp8"), ((capacity, 4), "uint8"))
    workspace.record("gather", name, max_model_len, head_dim, compress_ratio)
    values, scale_bytes = workspace.get_simultaneous(*specs)
    scale_fp32 = trace.alias(scale_bytes, trace.unique_name(name + ":gather-scale-fp32"),
        shape=(capacity,), strides_bytes=(4,), offset_bytes=scale_bytes.view.offset_bytes, dtype="fp32")
    request = {"ports": specs, "view_ids": (values.view.view_id, scale_bytes.view.view_id),
        "scale_fp32_view_id": scale_fp32.view.view_id,
        "capacity_rows": capacity, "source_max_model_len": max_model_len}
    return (values, scale_bytes), scale_fp32, request


def _fp8_indexer_source_fields(model, phase, spec_decode, max_model_len, block_size,
        q_lens, kv_lens, request_phases):
    if block_size is None or phase != "decode" and (spec_decode or max_model_len is None):
        return {}
    if max_model_len is None:
        raise NotImplementedError("FP8 DSA decode source pricing requires explicit maximum context metadata")
    fields = {"model_execution_version": "vllm_0_30_0", "source_deepgemm_snapshot": "vllm_0_30_cmake_pin",
        "source_q_scale": "none_folded_into_fp32_weights", "source_input_layout": "contiguous_aligned_16",
        "clean_logits": False, "source_context_lens_layout": "contiguous_int32_2d",
        "source_indices": "none", "source_kv_cache_layout": "paged_fp8_128_plus_fp32_scale",
        "source_block_table_inner_stride": 1,
        "source_schedule_metadata": "provided_current_context",
        "source_indexer_input_stage": "quantized_q_weights_and_cache_ready",
        "source_decode_layout": "native_contiguous", "source_candidate_blocks": "none",
        "source_parallel_mode": "pcp1_dcp1", "source_dense_mha_metadata_layer": "none",
        "source_topk_clear_state": ("upstream_k31_key_norm_quant_insert_ready"
            if model.is_kimi_k31_pro else "upstream_fused_norm_rope_ready"), "source_prefill_chunks": (),
        "indexer_topk_backend": "auto", "source_block_size": block_size, "source_max_model_len": max_model_len,
        "source_cost_model": "vllm_0_30_bounded_stage_roofline_v1",
        "source_tie_refinement_policy": "capacity_bound"}
    # Both sources use the full-device DeepGEMM budget. The kernel selector
    # binds the score grid and schedule extent from the executing rank's HWSpec.
    fields["source_sm_budget"] = "actual_hwspec_num_compute_units"
    if phase != "decode":
        fields.update(source_chunk_policy="one_request_per_chunk_analytical",
            source_prefill_chunks=_indexer_prefill_chunks(q_lens, kv_lens, request_phases))
    return fields


def _indexer_prefill_chunks(q_lens, kv_lens, request_phases):
    if type(q_lens) is _SourceAxis:
        return _SourceAxis(q_lens.name.removesuffix("index_q") + "chunks")
    cursor = sum(q for q, item in zip(q_lens, request_phases, strict=True) if item == "decode")
    chunks = []
    for q, kv, item in zip(q_lens, kv_lens, request_phases, strict=True):
        if item != "prefill":
            continue
        chunks.append({"token_start": cursor, "token_end": cursor + q, "kv_rows": kv,
            "skip_kv_gather": False, "gather_input_state": "not_materialized"})
        cursor += q
    return tuple(chunks)


def _bf16_sparse_source_fields(query, block_size):
    if block_size is None:
        return {}
    fields = {"model_execution_version": "vllm_0_30_0", "source_flashmla_snapshot": "vllm_0_30_cmake_pin",
        "source_attention_backend": "flashmla_sparse",
        "source_kv_cache_layout": "paged_bf16_rows_576", "source_index_inputs_layout": "contiguous_int32",
        "source_metadata_layout": "contiguous_int32_request_ids_and_block_table", "source_attn_sink": "none",
        "source_extra_cache": "none", "source_hisparse": False, "source_parallel_mode": "pcp1_dcp1",
        "tensor_iterator_source": "pytorch_2_13", "source_q_input_layout": "contiguous_unpadded",
        "source_q_backing_heads": 64, "source_index_remap_state": "build_current_indices",
        "source_index_remap_stream": "caller_stream", "source_block_size": block_size, "source_block_stride_rows": block_size,
        "source_cost_model": "vllm_0_30_bounded_stage_roofline_v1",
        "source_tie_refinement_policy": "capacity_bound"}
    # Read the actual caller view: ordinary q1/prefill may use the same
    # padded q_concat_buffer as a verify window, especially at TP8.
    _, heads, dim = query.shape
    padded = -(-heads // 64) * 64
    strides = query.view.strides_bytes
    if strides == (heads * dim * 2, dim * 2, 2):
        fields["source_q_backing_heads"] = heads
    elif strides == (padded * dim * 2, dim * 2, 2):
        fields["source_q_input_layout"] = "caller_padded_head_backing"
        fields["source_q_backing_heads"] = padded
    else:
        raise ValueError("DSA sparse source query has unsupported physical view strides")
    return fields


def _dsa_query_extent(trace, q_lens):
    """Keep FULL's public buffers distinct from its nonempty attention windows."""
    if isinstance(q_lens, _DSASequence):
        return q_lens.rows, {}
    rows = sum(q_lens)
    capture = trace._capture
    if capture is None or capture["runtime_mode"] != "FULL":
        return rows, {}
    physical = capture["model_input_tokens"]
    if physical == capture["logical_tokens"]:
        return rows, {}
    if capture["logical_tokens"] != rows or len(q_lens) != rows or capture["padding_slot_mapping"] != -1:
        raise ValueError("padded FULL DSA requires the worker's complete q1 prefix and masked slots")
    # GPUModelRunner pads num_actual_tokens, repeats the final query offset
    # and zeroes the tail sequence lengths. Never invent KV for these rows.
    return physical, {"source_graph_padding_program": "vllm_0_30_full_mla",
        "public_query_rows": physical, "public_output_rows": physical,
        "padding_seq_lens": (0,) * (physical - rows),
        "graph_padding_output_values_known": False, "padding_native_service_bound": False}


class SymbolicDSAIndexer(_DSAOperator):
    """Local useful indexer over a complete cache, with clear and insertion owned upstream."""

    def bind(self, *, q_lens, kv_lens, request_phases,
                 cache, topk_buffer, selection_source, prefill_attention_source=None,
                 workspace=None, source_max_model_len=None, num_speculative_tokens=0, prepared_indexer_decode=False,
                 pcp_replicated_cache=False, source_block_size=None):
        trace, model = self.trace, self.model
        if type(pcp_replicated_cache) is not bool or pcp_replicated_cache and (
                model.model_type != "glm_moe_dsa" or model.weight_dtype != "fp8" or num_speculative_tokens
                or source_max_model_len is None or prefill_attention_source != "force_sparse_mqa"):
            raise ValueError("replicated PCP indexer requires the eager GLM FP8 target and complete cache")
        self.pcp_replicated_cache = pcp_replicated_cache
        declaring = isinstance(q_lens, _DSASequence)
        self.phase = q_lens.phase if declaring else _dsa_source_phase(q_lens, kv_lens, request_phases, prefill_attention_source, num_speculative_tokens,
            flattened_decode=_dsa_sm90_k5_flattening(model, num_speculative_tokens))
        self.num_speculative_tokens = num_speculative_tokens
        self.spec_decode = q_lens.speculative if declaring else any(q > 1 for q, phase in zip(q_lens, request_phases) if phase == "decode")
        if type(prepared_indexer_decode) is not bool or (prepared_indexer_decode and (
                not _dsa_sm90_k5_flattening(model, num_speculative_tokens) or workspace is None)):
            raise ValueError("prepared indexer decode requires the SM90 FP8 depth-five source workspace")
        self.prepared_indexer_decode = prepared_indexer_decode
        if selection_source != "declared_causal_topk":
            raise NotImplementedError("DSA symbolic indexer needs an explicit causal top-k cardinality declaration")
        if (model.model_type != "glm_moe_dsa" and not model.is_kimi_k31_pro
                or not declaring and (not isinstance(kv_lens, tuple) or not kv_lens
                or any(type(length) is not int or length <= 0 for length in kv_lens))):
            raise ValueError("DSA decode indexer needs GLM and one positive context length per row")
        trace._check_tensor(cache)
        trace._check_tensor(topk_buffer)
        if (cache.dtype != "uint8" or len(cache.shape) != 2 or cache.shape[-1] != 132
                or topk_buffer.dtype != "int32" or len(topk_buffer.shape) != 2
                or not declaring and topk_buffer.shape[0] < sum(q_lens) or topk_buffer.shape[-1] != model.index_topk):
            raise ValueError("DSA indexer requires its typed FP8 cache and shared INT32 top-k buffer")
        self.model, self.kv_lens, self.cache, self.topk_buffer = model, kv_lens, cache, topk_buffer
        self.q_lens, self.phases = q_lens, request_phases
        self.prefill_attention_source = prefill_attention_source
        if (workspace is None) != (source_max_model_len is None):
            raise ValueError("DSA gather workspace and source maximum length must be supplied together")
        if workspace is not None:
            if not isinstance(workspace, ForwardWorkspace) or workspace.trace is not trace:
                raise ValueError("DSA indexer workspace must belong to this physical-rank source trace")
            if (type(source_max_model_len) is not int
                    or not declaring and not max(kv_lens) <= source_max_model_len <= model.max_position_embeddings):
                raise ValueError("DSA indexer workspace needs an explicit maximum length covering the contexts")
        self.workspace, self.max_model_len = workspace, source_max_model_len
        self.source_block_size = source_block_size
        if source_block_size is not None and (
                type(source_block_size) is not int or source_block_size <= 0 or source_block_size % 16 or declaring
                or pcp_replicated_cache or trace.mla_decode_layout is not None or num_speculative_tokens
                or workspace is None or cache.shape[0] < sum(kv_lens)
                or self.phase == "decode" and source_block_size != 64
                or self.phase != "decode" and (self.phase != "prefill" or len(q_lens) != 1
                    or prefill_attention_source != "force_sparse_mqa")):
            raise ValueError("paged V32 indexer requires a complete ordinary cache and workspace")

    def _check_prepared_inputs(self, query, weights, rows):
        # The two fused producers own the clear, cache insertion and Q scale.
        # Merely presenting tensors with matching dtypes proves none of these.
        trace = self.trace
        for first, second, variant in ((self.cache, self.topk_buffer, "dsv32_fused_norm_rope"),
                                       (query, weights, "dsv32_fused_q")):
            writer = trace._writers[first.view.allocation_id]
            if writer is None or writer != trace._writers[second.view.allocation_id]:
                raise ValueError(f"prepared V32 indexer requires the same {variant} producer for both ports")
            producer = trace._nodes[writer]
            if (producer.variant != variant or producer.attributes["has_indexer"] is not True
                    or producer.shape["rows"] != rows or "valid_cache_rows" in producer.attributes
                    or variant == "dsv32_fused_norm_rope" and (
                        producer.attributes["cache_slot_scope"] != "all_rows_valid_slots_projection"
                        or producer.shape["topk"] != self.model.index_topk)
                    or any(not t.is_contiguous or t.view.offset_bytes % 16
                        or t.view.view_id not in producer.attributes["symbolic_tensor_outputs"]
                        for t in (first, second))):
                raise ValueError(f"prepared V32 indexer requires complete aligned {variant} outputs")

    def __call__(self, query, weights):
        layout = self.trace.mla_decode_layout
        if layout is not None:
            return layout.sparse_index(self, query, weights)
        return self._score(query, weights)

    def _score(self, query, weights, *, context=None):
        model = self.model
        rows, padding = _dsa_query_extent(self.trace, self.q_lens)
        self.trace._check_tensor(query)
        self.trace._check_tensor(weights)
        if (query.shape != (rows, model.index_n_heads, model.index_head_dim) or query.dtype != "fp8"
                or weights.shape != (rows, model.index_n_heads) or weights.dtype != "fp32"):
            raise ValueError("DSA indexer consumes FP8 Q and folded FP32 head weights")
        block_size = self.source_block_size
        if block_size is not None:
            if context is not None or padding:
                raise ValueError("prepared V32 indexer requires unpadded rows and an unpartitioned cache")
            self._check_prepared_inputs(query, weights, rows)
        elif model.weight_dtype == "fp8" or model.is_kimi_k31_pro:
            # Existing packed and K3.1 programs declare their own 64-row pages.
            block_size = 64
        gather_views, scale_fp32, gather_request = (), None, None
        if self.phase != "decode" and self.workspace is not None:
            gather_views, scale_fp32, gather_request = _fp8_indexer_gather_workspace(
                self.trace, self.workspace, self.name, max_model_len=self.max_model_len,
                head_dim=model.index_head_dim, compress_ratio=1)
        if isinstance(self.q_lens, _DSASequence):
            port = self.q_lens.port
            q_lens, kv_lens, phases = port("index_q"), port("index_kv"), port("index_phases")
            batch, longest, history, topk = map(port, ("index_batch", "index_query", "history", "topk"))
            spec_decode = self.spec_decode and not self.prepared_indexer_decode
            flattening = {}
            if self.prepared_indexer_decode and self.spec_decode:
                flattening = {key: port(key) for key in ("source_logical_q_lens", "source_logical_kv_lens",
                    "source_logical_request_phases", "source_decode_metadata_program", "source_metadata_scope")}
        else:
            q_lens, kv_lens, phases, flattening = _dsa_flattened_decode_metadata(
                model, self.q_lens, self.kv_lens, self.phases, self.num_speculative_tokens,
                prepared_indexer=self.prepared_indexer_decode or (
                    model.is_kimi_k31_pro and self.num_speculative_tokens + 1 not in (1, 2, 4)))
            spec_decode = self.spec_decode and not flattening
            batch, longest, history = len(q_lens), max(q_lens), max(kv_lens)
            topk = min(model.index_topk, history)
        node = self.node(OperatorType.EAGER_ATTN, {"batch": batch, "q_len": longest,
            "kv_len": history, "num_query_heads": model.index_n_heads,
            "head_dim": model.index_head_dim, "topk": topk},
            "int32", "dsa_indexer_" + self.phase, {"source_component": (
                "kimi_k31_indexer" if model.is_kimi_k31_pro else "vllm_0_30_symbolic_dsa_indexer"),
                "causal": True, "score_accumulator_dtype": "fp32", "score_function": "weighted_dot_product_topk",
                "cache_layout": "paged_mla_indexer", "cache_quantization": "fp8_e4m3_with_ue8m0_scale",
                "q_lens": q_lens, "kv_lens": kv_lens, "request_phases": phases,
                "topk_capacity": model.index_topk, "topk_index_dtype": "int32", "topk_sentinel": -1,
                "mathematical_program": ("dsa_weighted_relu_specdecode_v1" if spec_decode else
                    "dsa_weighted_relu_topk_v1" if self.phase == "decode" else
                    "dsa_weighted_relu_dense_mha_v1" if self.prefill_attention_source == "dense_mha_fresh" else
                    "dsa_weighted_relu_force_mqa_v1"),
                "prefill_attention_source": self.prefill_attention_source, "context_parallel_size": 1,
                **({"num_speculative_tokens": self.num_speculative_tokens,
                    "decode_threshold": self.num_speculative_tokens + 1} if spec_decode else {}),
                "skip_topk_buffer_clear": True, **padding,
                "selection_cardinality_source": "declared_causal_topk",
                "symbolic_prefill_gather_workspace": gather_request,
                **_fp8_indexer_source_fields(model, self.phase, spec_decode, self.max_model_len,
                    block_size, q_lens, kv_lens, phases), **flattening,
                "symbolic_workspace_complete": False,
                # The scorer itself has one complete KV partition. Keep
                # the source PCP layout distinct from an ordinary CP1 call.
                **({"source_parallel_mode": "pcp_replicated_cache_dcp1"} if self.pcp_replicated_cache else {}),
                "score_backing_bound": block_size is not None and not spec_decode})
        if context is not None:
            node = node.with_attributes({**node.attributes, **context})
        active = self.topk_buffer if self.topk_buffer.shape[0] == rows else self.topk_buffer.narrow(0, 0, rows)
        return self.trace.call(node, (query, weights, self.cache), shape=active.shape, dtype="int32",
            out=active, writes=gather_views)


class SymbolicAttentionStateMerge(SymbolicOperator):
    """Attention states with explicit empty rows and O/LSE storage.

    The source merge kernel's rounded branches, instruction program and
    launch are not asserted by this useful mathematical program.
    Empty prefix rows explicitly declare zero O and negative-infinity LSE.
    """

    def __call__(self, prefix, prefix_lse, suffix, suffix_lse, *, out, out_lse=None, inplace=False,
                 empty_prefix_rows=0, empty_suffix_rows=0, cuda_pack_merge=False, decode=None):
        for value in (prefix, prefix_lse, suffix, suffix_lse, out):
            self.trace._check_tensor(value)
        if out_lse is not None:
            self.trace._check_tensor(out_lse)
        if (len(prefix.shape) != 3 or prefix.dtype not in ("bf16", "fp16") or suffix.shape != prefix.shape
                or suffix.dtype != prefix.dtype or out.shape != prefix.shape or out.dtype != prefix.dtype):
            raise ValueError("attention state merge requires matching BF16 or FP16 row/head/value ports")
        rows, heads, width = prefix.shape
        if type(empty_prefix_rows) is not int or not 0 <= empty_prefix_rows <= rows:
            raise ValueError("attention merge empty-prefix rows must be within the output rows")
        if (type(empty_suffix_rows) is not int or not 0 <= empty_suffix_rows <= rows
                or empty_suffix_rows and (out_lse is None or empty_prefix_rows > empty_suffix_rows or inplace)):
            raise ValueError("masked context accumulation requires independent O/LSE and nested empty rows")
        if (prefix_lse.shape != (heads, rows) or suffix_lse.shape != (heads, rows)
                or prefix_lse.dtype != "fp32" or suffix_lse.dtype != "fp32"):
            raise ValueError("attention state merge requires FP32 head/row LSE ports")
        if (out_lse is not None and (out_lse.shape != prefix_lse.shape or out_lse.dtype != "fp32")):
            raise ValueError("attention state merge LSE output must match its FP32 head/row inputs")
        if type(inplace) is not bool:
            raise TypeError("attention state merge in-place contract must be boolean")
        if inplace:
            if (out_lse is None or out.view != prefix.view or out_lse.view != prefix_lse.view
                    or out.view.allocation_id == suffix.view.allocation_id
                    or out_lse.view.allocation_id == suffix_lse.view.allocation_id):
                raise ValueError("context accumulation requires exact prefix O/LSE aliases and independent suffix states")
        elif (out.view.allocation_id in (prefix.view.allocation_id, suffix.view.allocation_id)
                or (out_lse is not None and out_lse.view.allocation_id in
                    (prefix_lse.view.allocation_id, suffix_lse.view.allocation_id))):
            raise NotImplementedError("ordinary MLA final merge requires independent output storage")
        merge_views = {}
        if cuda_pack_merge:
            if (prefix.dtype != "bf16" or width not in (128, 512) or empty_prefix_rows or empty_suffix_rows
                    or not out.is_contiguous or width == 512 and out_lse is not None):
                raise NotImplementedError("SM90 merge needs live BF16 states and a supported output layout")
            if width == 128 and (not prefix.is_contiguous or not suffix.is_contiguous):
                raise NotImplementedError("MLA context merge needs contiguous partial outputs")
            # merge_attn_states.cu addresses tokens as heads*head_stride.
            # FlashMLA returns a logical head prefix in a wider arena. Pack
            # both live slices only when a second token can reach the gap.
            def prepare(value, role):
                if rows == 1 or value.view.strides_bytes[0] == heads * value.view.strides_bytes[1]:
                    return value
                dest = self.trace.tensor(self.trace.unique_name(self.name + ":" + role + "-packed"),
                    value.shape, value.dtype)
                return SymbolicCopy(self.trace, self.name + ":" + role + "-pack", self.pool_name)(
                    value, dest, torch213_copy=True)
            prefix, suffix = prepare(prefix, "prefix"), prepare(suffix, "suffix")
            from math import gcd
            ports = (prefix, suffix, out, prefix_lse, suffix_lse)
            if out_lse is not None:
                ports += (out_lse,)
            merge_views["cuda_merge_views"] = tuple(
                (tuple(stride // view.view.element_bytes for stride in view.view.strides_bytes),
                 gcd(16, view.view.offset_bytes)) for view in ports)
        node = self.node(OperatorType.VECTOR, {"element_count": rows * heads * width,
            "rows": rows, "heads": heads, "head_dim": width, "dtype_bytes": 2}, prefix.dtype,
            "vllm_attention_state_merge", {"source_component": "symbolic_mla_context_merge",
                "mathematical_program": ("vllm_0_27_1_masked_context_merge_v1" if empty_suffix_rows else
                    "sglang_0_5_19_empty_prefix_lse_merge_flops_bytes_v1" if empty_prefix_rows
                    else "vllm_0_30_nonempty_lse_merge_flops_bytes_v1"),
                **({"empty_prefix_rows": empty_prefix_rows} if empty_prefix_rows else {}),
                **({"empty_suffix_rows": empty_suffix_rows} if empty_suffix_rows else {}),
                "output_lse": out_lse is not None, "symbolic_workspace_complete": False, **merge_views,
                **({} if decode is None else decode)})
        inputs = (prefix, prefix_lse, suffix, suffix_lse)
        return self.trace.call(node, inputs, shape=out.shape, dtype=out.dtype, out=out,
            writes=() if out_lse is None else (out_lse,))


class SymbolicMLACacheUpdate(SymbolicOperator):
    """BF16 or packed FP8 latent/RoPE append into a logical MLA cache pool."""

    def __init__(self, trace, name, pool, cache, slot_mapping, *, latent_dim, rope_dim, slots, sglang_dummy_rows=0,
                 k31_bf16=False, dummy_run=False, eagle_page=None):
        super().__init__(trace, name, pool)
        trace._check_tensor(cache)
        trace._check_tensor(slot_mapping)
        if type(dummy_run) is not bool or type(k31_bf16) is not bool:
            raise TypeError("MLA dummy and K3.1 source flags must be boolean")
        if dummy_run and (not k31_bf16 or slots != (-1,)):
            raise ValueError("K3.1 dummy MLA append requires exactly one PAD slot")
        # Native tuples with native integer elements cannot change after the
        # first successful constructor. Identity avoids bool/float equality
        # collisions; capacity and dummy-tail policy remain part of the proof.
        open_slots = trace._sequence_ports is not None and type(slots) is _SourceAxis
        self.eagle_page = eagle_page
        if eagle_page is not None:
            # The draft uses ordinary concat_and_cache_mla on a view of
            # the last page in each block shared by 24 target MLA layers.
            if (type(eagle_page) is not tuple or len(eagle_page) != 2
                    or any(type(n) is not int for n in eagle_page)
                    or len(cache.shape) != 3 or cache.dtype != "bf16"
                    or (latent_dim, rope_dim) != (512, 64) or cache.shape[2] != 576
                    or cache.shape[1] % 16 or eagle_page != (25 * cache.shape[1] * 1152, 24 * cache.shape[1] * 1152)
                    or cache.view.strides_bytes != (eagle_page[0], 1152, 2)
                    or cache.view.offset_bytes != eagle_page[1]
                    or open_slots or k31_bf16 or sglang_dummy_rows or dummy_run):
                raise ValueError("K3 EAGLE requires its distinct BF16 MLA page in each scheduler block")
        capacity = cache.shape[0] if eagle_page is None else cache.shape[0] * cache.shape[1]
        cacheable = (type(trace) is ForwardTrace and type(slots) is tuple and len(slots) > 1
            and type(sglang_dummy_rows) is int and len(cache.shape) == 2
            and type(cache.shape[0]) is int)
        proved = (cacheable and trace._has_mla_slot_proof(
            slots, cache.shape[0], sglang_dummy_rows))
        packed = cache.dtype == "uint8"
        if (any(type(width) is not int or width <= 0 for width in (latent_dim, rope_dim))
                or eagle_page is None and len(cache.shape) != 2 or (cache.dtype, cache.shape[-1]) not in (
                    ("bf16", latent_dim + rope_dim), ("uint8", 656))
                or packed and ((latent_dim, rope_dim) != (512, 64) or sglang_dummy_rows)
                or not open_slots and (not isinstance(slots, tuple) or not slots)
                or not open_slots and not proved and any(
                    type(slot) is not int or not (-1 if dummy_run else 0) <= slot < capacity for slot in slots)
                or open_slots and (len(slot_mapping.shape) != 1 or packed)
                or not open_slots and slot_mapping.shape != (len(slots),)
                or slot_mapping.dtype != "int64"):
            raise ValueError("MLA cache update requires BF16 or packed 512+64 storage and distinct declared INT64 slots")
        if type(sglang_dummy_rows) is not int or open_slots and sglang_dummy_rows or not open_slots and not 0 <= sglang_dummy_rows < len(slots):
            raise ValueError("SGLang graph cache update requires a bounded explicit dummy-row count")
        if not open_slots and not proved and not dummy_run:
            active = slots[:-sglang_dummy_rows] if sglang_dummy_rows else slots
            if (len(set(active)) != len(active) or (sglang_dummy_rows and (
                    slots[-sglang_dummy_rows:] != (0,) * sglang_dummy_rows or 0 in active))):
                raise ValueError("MLA cache slots must be distinct except declared SGLang dummy tail writes to reserved0")
            if cacheable:
                trace._remember_mla_slot_proof(slots, cache.shape[0], sglang_dummy_rows)
        self.cache, self.slot_mapping, self.slots = cache, slot_mapping, slots
        self.sglang_dummy_rows = sglang_dummy_rows
        self.latent_dim, self.rope_dim = latent_dim, rope_dim
        self.packed = packed
        if k31_bf16 and (packed or sglang_dummy_rows or (latent_dim, rope_dim) != (512, 64)):
            raise ValueError("K3.1 MLA cache source requires BF16 512+64 rows")
        self.k31_bf16 = k31_bf16
        self.dummy_run = dummy_run

    def __call__(self, latent, rope):
        rows, width = self.slot_mapping.shape[0] if type(self.slots) is _SourceAxis else len(self.slots), self.latent_dim + self.rope_dim
        for value in (latent, rope):
            self.trace._check_tensor(value)
        if (latent.dtype != "bf16" or latent.shape != (rows, self.latent_dim)
                or rope.dtype != "bf16" or rope.shape != (rows, 1, self.rope_dim)):
            raise ValueError("MLA cache append requires matching BF16 normalized latent and rotated key")
        facts = {}
        aligned = ((self.latent_dim, self.rope_dim) == (512, 64) and not self.packed and not self.sglang_dummy_rows
            and all(value.view.strides_bytes[-1] == 2 and value.view.strides_bytes[0] % 32 == 0
                and value.view.offset_bytes % 32 == 0 for value in (latent, rope, self.cache))
            and self.slot_mapping.view.strides_bytes == (8,) and self.slot_mapping.view.offset_bytes % 32 == 0)
        if self.k31_bf16:
            if not aligned:
                raise NotImplementedError("K3.1 BF16 MLA append requires sector-aligned unit-stride rows and slots")
            facts["mla_append_source"] = "k31_bf16_aligned_512_64_valid_slots"
        elif aligned:
            facts["mla_append_layout"] = "bf16_aligned_512_64_distinct_live_slots"
        node = self.node(OperatorType.KV_UPDATE, {"elements": 0 if self.dummy_run else rows * width, "seq_len": rows,
            "compressed_dim": width, **({"cache_token_bytes": 656, "scale_bytes_per_token": 16}
                if self.packed else {})}, self.cache.dtype, "mla_kv_cache", {**facts,
                "source_component": "symbolic_mla_cache_update", "cache_layout": "paged_mla",
                "cache_write_semantics": "all_PAD_no_store" if self.dummy_run else "append",
                "symbolic_slot_mapping": self.slots,
                **({"source_dummy_run": True, "cache_write_valid_rows": 0} if self.dummy_run else {}),
                "source_dummy_dependency_payload_bytes": 0,
                **({"quantization": "fp8_ds_mla"} if self.packed else {}),
                **({"sglang_graph_dummy_rows": self.sglang_dummy_rows,
                    "dummy_cache_slot": 0, "dummy_cache_disjointness": "caller_declared_not_observed"}
                    if self.sglang_dummy_rows else {}),
                **({"eagle_mla_page": self.eagle_page, "slot_mapping_scope": "native_scheduler_page_slots",
                    "source_model_execution_version": "vllm_0_30_0"} if self.eagle_page is not None else
                    {"slot_mapping_scope": "declared_logical_pool_not_native_pages"})})
        inputs = (latent, rope, self.slot_mapping)
        if self.dummy_run:
            self.trace.call_effect(node, inputs)
        else:
            self.trace.call(node, inputs, shape=self.cache.shape, dtype=self.cache.dtype, out=self.cache)


class SymbolicDSAIndexCacheUpdate(SymbolicOperator):
    """PCP's separate BF16 index K quantize/cache insert, with real slots."""

    def __init__(self, trace, name, pool, cache, slot_mapping, *, slots, key_dim=128, kimi_k31=False, topk_buffer=None,
                 dummy_run=False):
        super().__init__(trace, name, pool)
        for tensor in (cache, slot_mapping):
            trace._check_tensor(tensor)
        if type(dummy_run) is not bool or type(kimi_k31) is not bool:
            raise TypeError("DSA dummy and K3.1 source flags must be boolean")
        if dummy_run and (not kimi_k31 or slots != (-1,)):
            raise ValueError("K3.1 dummy index append requires exactly one PAD slot")
        if (key_dim != 128 or cache.dtype != "uint8" or len(cache.shape) != 2 or cache.shape[1] != 132
                or not isinstance(slots, tuple) or not slots or len(set(slots)) != len(slots)
                or any(type(slot) is not int or not (-1 if dummy_run else 0) <= slot < cache.shape[0] for slot in slots)
                or slot_mapping.dtype != "int64" or slot_mapping.shape != (len(slots),)):
            raise ValueError("PCP index-cache insert requires actual BF16-128 keys and distinct valid slots")
        self.cache, self.slot_mapping, self.slots, self.key_dim = cache, slot_mapping, slots, key_dim
        if kimi_k31:
            if (topk_buffer is None or topk_buffer.dtype != "int32" or len(topk_buffer.shape) != 2
                    or topk_buffer.shape[0] < len(slots) or topk_buffer.shape[1] != 2048):
                raise ValueError("K3.1 cache writer needs the shared INT32 top2048 row buffer")
            trace._check_tensor(topk_buffer)
        elif topk_buffer is not None:
            raise ValueError("separate index-cache insertion has no top-k buffer")
        self.topk_buffer = topk_buffer
        self.kimi_k31 = kimi_k31
        self.dummy_run = dummy_run

    def __call__(self, key):
        rows = len(self.slots)
        self.trace._check_tensor(key)
        if key.shape != (rows, self.key_dim) or key.dtype != "bf16":
            raise ValueError("PCP index insert requires matching normalized BF16 rows")
        node = self.node(OperatorType.KV_UPDATE,
            {"elements": 0 if self.dummy_run else rows * 132, "seq_len": rows,
             "key_dim": self.key_dim, "scale_bytes_per_token": 4},
            "uint8", "dsa_fp8_index_cache", {"source_component": (
                "kimi_k31_index_cache_update" if self.kimi_k31 else "symbolic_dsa_index_cache_update"),
                "cache_layout": "paged_mla_indexer",
                "cache_write_semantics": "all_PAD_no_store" if self.dummy_run else "append",
                "quantization": "fp8_e4m3_with_ue8m0_scale", "symbolic_slot_mapping": self.slots,
                **({"source_dummy_run": True, "cache_write_valid_rows": 0} if self.dummy_run else {}),
                **({"fused_index_key_norm": "fp32_layernorm_with_affine", "topk_capacity": self.topk_buffer.shape[1],
                    "symbolic_workspace_complete": False} if self.kimi_k31 else {}),
                "slot_mapping_scope": "declared_logical_pool_not_native_pages"})
        writes = () if self.topk_buffer is None else (self.topk_buffer,)
        inputs = (key, self.slot_mapping)
        if self.dummy_run:
            self.trace.call_effect(node, inputs, writes=writes)
        else:
            self.trace.call(node, inputs, shape=self.cache.shape, dtype="uint8", out=self.cache, writes=writes)


def _fa3_mla_table_width(page, max_len):
    # AttentionSpec.max_num_blocks_per_req and BlockTable.get_block_table_width.
    from math import gcd
    alignment = 128 // gcd(page, 128)
    return -(-max_len // (page * alignment)) * alignment


def _fa3_mla_slots(pages, q_lens, kv_lens, max_len, *, backend="FA3 MLA"):
    """Resolve only live block-table entries. Page zero is the null block."""
    count, page, width, table = pages
    if (any(type(x) is not int or not 0 < x < 2**31 for x in (count, page, width, max_len))
            or page % 16 or width != _fa3_mla_table_width(page, max_len)
            or type(table) is not tuple or len(table) != len(q_lens) or len(kv_lens) != len(q_lens)):
        raise ValueError(f"{backend} requires a compatible INT32 native block table")
    seen, writable, slots = set(), set(), []
    for blocks, q, kv in zip(table, q_lens, kv_lens, strict=True):
        if (type(q) is not int or type(kv) is not int or not 0 < q <= kv <= max_len
                or type(blocks) is not tuple or not -(-kv // page) <= len(blocks) <= width
                or any(type(b) is not int or not 0 < b < count for b in blocks)
                or len(set(blocks)) != len(blocks)):
            raise ValueError(f"{backend} requires distinct valid pages covering the complete context")
        # Prefix caching can share read-only history. A block receiving
        # new tokens must be private, including a partially filled tail.
        writes = blocks[(kv - q) // page : -(-kv // page)]
        if seen.intersection(writes) or writable.intersection(blocks):
            raise ValueError(f"{backend} append cannot alias another request's pages")
        seen.update(blocks)
        writable.update(writes)
        slots.extend(blocks[i // page] * page + i % page for i in range(kv - q, kv))
    return tuple(slots)


@dataclass(frozen=True, slots=True)
class _MLACachePages:
    """Native storage already checked against this batch's reads and writes."""

    pages: tuple
    q_lens: tuple
    kv_lens: tuple
    max_len: int
    slots: tuple

    def __post_init__(self):
        if (type(self.pages) is not tuple or type(self.q_lens) is not tuple
                or type(self.kv_lens) is not tuple or type(self.slots) is not tuple
                or self.slots != _fa3_mla_slots(self.pages, self.q_lens, self.kv_lens, self.max_len, backend="K3 MLA")):
            raise ValueError("K3 MLA append slots disagree with the native block table")


class SymbolicMLALatentDecode(SymbolicOperator):
    """Declared BF16 FlashMLA public O/LSE shapes and useful dense math."""

    def __init__(self, trace, name, pool, *, heads, kv_lens, cache, q_lens=None,
                 source_profile=None, source_batch_invariant=None, sglang_dummy_rows=0,
                 source_rows=None, source_batch=None, source_query_length=None, cache_pages=None):
        super().__init__(trace, name, pool)
        trace._check_tensor(cache)
        dynamic = trace._sequence_ports is not None and type(kv_lens) is _SourceAxis
        if (type(heads) is not int or heads <= 0 or not dynamic and (not isinstance(kv_lens, tuple) or not kv_lens
                or any(type(length) is not int or length <= 0 for length in kv_lens))
                or cache.dtype != "bf16" or len(cache.shape) != 2 or cache.shape[-1] != 576):
            raise ValueError("MLA decode math requires BF16576 latent cache and positive contexts")
        if type(sglang_dummy_rows) is not int or dynamic and sglang_dummy_rows or not dynamic and not 0 <= sglang_dummy_rows < len(kv_lens):
            raise ValueError("SGLang graph attention requires a bounded explicit dummy-row count")
        queries = (1,) * len(kv_lens) if q_lens is None and not dynamic else q_lens
        if not dynamic and (not isinstance(queries, tuple) or len(queries) != len(kv_lens)
                or any(type(q) is not int or not 1 <= q <= 128 for q in queries)
                or len(set(queries)) != 1):
            raise ValueError("MLA decode requires uniform positive queries<=128 within every context")
        if dynamic and (type(queries) is not _SourceAxis or source_rows is None or source_batch is None or source_query_length != 1):
            raise NotImplementedError("open MLA decode currently requires its Q1 row, batch and context ports")
        if source_profile not in (None, "vllm_0_27_1_causal_flashmla_bf16_source", "sglang_0_5_19_causal_flashmla_bf16_source",
                "vllm_0_30_causal_flashmla_bf16_source"):
            raise NotImplementedError("MLA multiquery requires its explicit FlashMLA source")
        if ((not dynamic and queries[0] > 1 and source_profile is None)
                or (source_profile not in (None, "vllm_0_30_causal_flashmla_bf16_source") and source_batch_invariant is not False)
                or (source_profile == "vllm_0_30_causal_flashmla_bf16_source" and source_batch_invariant is not None)
                or (source_profile is None and source_batch_invariant is not None)):
            raise NotImplementedError("FlashMLA uniform queries require explicit source and BATCH_INVARIANT=False")
        if cache_pages is not None:
            # A mixed batch may pass just its leading decode requests here.
            if (type(cache_pages) is not _MLACachePages or dynamic or sglang_dummy_rows
                    or cache_pages.kv_lens[:len(kv_lens)] != kv_lens
                    or cache_pages.q_lens[:len(kv_lens)] != queries
                    or cache_pages.pages[0] * cache_pages.pages[1] != cache.shape[0]):
                raise ValueError("MLA cache page ownership must match the actual query prefix and backing")
        if not dynamic:
            active_count = len(kv_lens) - sglang_dummy_rows
            if any(q > k for q, k in zip(queries[:active_count], kv_lens[:active_count])):
                raise ValueError("MLA active queries must fit within every context")
            if sglang_dummy_rows:
                dummy_lengths = kv_lens[-sglang_dummy_rows:]
                valid_windows = (((1,) * sglang_dummy_rows, (4,) * sglang_dummy_rows)
                    if queries[0] == 3 else (((1,) * sglang_dummy_rows,) if queries[0] == 1 else ()))
                if (source_profile != "sglang_0_5_19_causal_flashmla_bf16_source"
                        or dummy_lengths not in valid_windows):
                    raise ValueError("SGLang graph dummy attention requires its explicit decode/verify/extend window")
                # Anonymous rows share one reserved slot0, not independent histories.
                # Its backing must still be disjoint from every active cache row.
                required_cache_rows = sum(kv_lens[:-sglang_dummy_rows]) + 64
            else:
                required_cache_rows = sum(kv_lens)
            if cache_pages is None and cache.shape[0] < required_cache_rows:
                raise ValueError("MLA cache backing must cover active contexts and any reserved dummy slot0")
        self.heads, self.kv_lens, self.cache, self.q_lens = heads, kv_lens, cache, queries
        self.source_rows, self.source_batch, self.source_query_length = source_rows, source_batch, source_query_length
        self.sglang_dummy_rows = sglang_dummy_rows
        self.source_profile, self.source_batch_invariant = source_profile, source_batch_invariant
        self.launch_source_identity = {
            "vllm_0_27_1_causal_flashmla_bf16_source": ("vllm_0_27_1", "vllm_0_27_1_cmake_pin"),
            "vllm_0_30_causal_flashmla_bf16_source": ("vllm_0_30_0", "vllm_0_30_cmake_pin"),
        }[source_profile] if source_profile in (
            "vllm_0_27_1_causal_flashmla_bf16_source", "vllm_0_30_causal_flashmla_bf16_source") else None

    def __call__(self, query, *, public_output_rows=None, partition=None):
        self.trace._check_tensor(query)
        dynamic = type(self.kv_lens) is _SourceAxis
        rows = self.source_rows if dynamic else sum(self.q_lens)
        batch = self.source_batch if dynamic else len(self.kv_lens)
        query_length = self.source_query_length if dynamic else self.q_lens[0]
        physical_rows = rows if public_output_rows is None else public_output_rows
        if (not dynamic and (type(physical_rows) is not int or physical_rows < rows)
                or (public_output_rows is not None and (query_length != 1 or self.sglang_dummy_rows))
                or query.dtype != "bf16" or query.shape != (physical_rows, self.heads, 576)):
            raise ValueError("MLA decode consumes all declared BF16 absorbed query rows")
        node = self.node(OperatorType.FLASH_ATTN, {"batch": batch, "q_len": query_length,
            "kv_len": self.kv_lens if dynamic else max(self.kv_lens), "num_query_heads": self.heads,
            "qk_head_dim": 576, "v_head_dim": 512, "kv_lora_rank": 512}, "bf16", "mla_decode", {
                "source_component": "symbolic_mla_decode_mathematical", "causal": True,
                "source_query_dtype": query.dtype, "source_cache_dtype": self.cache.dtype,
                "source_query_shape": query.shape, "source_cache_shape": self.cache.shape,
                **({"source_flashmla_launch_identity": self.launch_source_identity}
                    if self.launch_source_identity is not None else {}),
                **({"flashmla_operand_layout": (
                    query.view.strides_bytes, query.view.offset_bytes,
                    self.cache.view.strides_bytes, self.cache.view.offset_bytes),
                    "symbolic_tensor_input_allocations": (query.view.allocation_id, self.cache.view.allocation_id)}
                    if self.source_profile == "vllm_0_30_causal_flashmla_bf16_source" else {}),
                "kv_layout": "mla", "kv_dist": "uniform", "q_lens": self.q_lens, "kv_lens": self.kv_lens,
                "full_cuda_graphs": False, "max_cudagraph_capture_size": 0,
                **({"source_graph_padding_program": "vllm_0_30_full_mla",
                    "public_query_rows": physical_rows, "public_output_rows": physical_rows,
                    "padding_seq_lens": (0,) * (physical_rows - rows),
                    "graph_padding_output_values_known": False,
                    "padding_native_service_bound": False} if public_output_rows is not None else {}),
                **({"sglang_graph_dummy_rows": sum(self.q_lens[-self.sglang_dummy_rows:]),
                    "sglang_graph_dummy_requests": self.sglang_dummy_rows, "dummy_cache_slot": 0,
                    "dummy_cache_disjointness": "caller_declared_not_observed"} if self.sglang_dummy_rows else {}),
                "mathematical_program": ("bf16_mla_decode_softmax_v1" if dynamic else "bf16_mla_causal_empty_rows_softmax_v1"
                    if any(q > k for q, k in zip(self.q_lens, self.kv_lens)) else "bf16_mla_decode_softmax_v1"),
                "symbolic_workspace_complete": False})
        if partition is not None:
            target, stats, metadata = partition
            if (query_length != 1 or public_output_rows is not None or self.sglang_dummy_rows
                    or target.shape != (rows, self.heads, 512) or target.dtype != "bf16"
                    or stats.shape != (rows, self.heads) or stats.dtype != "fp32"
                    or tuple(hi - lo for lo, hi in metadata["context_key_intervals"]) != self.kv_lens):
                raise ValueError("MLA partial needs one query per nonempty interval and matching latent/LSE outputs")
            node = node.with_attributes({**node.attributes, **metadata})
            self.trace.call(node, (query, self.cache), shape=target.shape, dtype=target.dtype, out=target,
                            writes=(stats.view_as_shape(rows, self.heads, 1),))
            return target, stats
        if query_length > 1:
            query_view = query.view_as_shape(batch, query_length, self.heads, 576)
            output, lse = self.trace.call_outputs(node, (query_view, self.cache), outputs=(
                ("latent", (batch, query_length, self.heads, 512), "bf16"),
                ("lse", (batch, self.heads, query_length), "fp32")))
            return output.view_as_shape(rows, self.heads, 512), lse
        return self.trace.call_outputs(node, (query, self.cache), outputs=(
            ("latent", (physical_rows, self.heads, 512), "bf16"), ("lse", (physical_rows, self.heads, 1), "fp32")))


def _sparse_remap(q_lens, capacity, heads, indexer_type, reused_selection):
    # A recurrent draft reuses retained IDs but remaps them for its own context.
    if len(set(q_lens)) != 1 or q_lens[0] > glm_sm90_decode_threshold(heads) or sum(q_lens) > capacity:
        return "vllm_index_remap_caller"
    return "vllm_index_group_build" if indexer_type == "full" or reused_selection else "vllm_index_group_reuse"


class SymbolicDSASparseAttention(_DSAOperator):
    """Useful latent-attention math with source public output/LSE backing.

    Logical-to-physical index conversion, ignored backend return, score and
    library scratch remain unbound. This partial storage projection cannot
    stand in for complete backend/workspace or normal-capacity acceptance.
    """

    def bind(self, *, tp_size, q_lens, kv_lens, request_phases,
                 cache, topk_buffer, indexer_type, selection_source, prefill_attention_source=None,
                 num_speculative_tokens=0, reused_selection_kv_lens=None, pcp_source=False, window_tokens=None,
                 window_reference_spans=None, packed_schedule_build=None, packed_prefill_workspace=None,
                 packed_index_capacity=None, source_block_size=None, k31_query_alignment=None):
        trace, model = self.trace, self.model
        if model.is_kimi_k31_pro:
            if type(k31_query_alignment) is not int or k31_query_alignment not in (64, 128):
                raise ValueError("K3.1 sparse attention requires its BF16 query alignment")
        elif k31_query_alignment is not None:
            raise ValueError("K3.1 query alignment requires a K3.1 model")
        self.query_alignment = k31_query_alignment if model.is_kimi_k31_pro else 64
        declaring = isinstance(q_lens, _DSASequence)
        self.phase = q_lens.phase if declaring else _dsa_source_phase(q_lens, kv_lens, request_phases, prefill_attention_source, num_speculative_tokens,
            flattened_decode=_dsa_sm90_k5_flattening(model, num_speculative_tokens))
        self.num_speculative_tokens = num_speculative_tokens
        self.phases = request_phases
        self.spec_decode = q_lens.speculative if declaring else any(q > 1 for q, phase in zip(q_lens, request_phases) if phase == "decode")
        if not declaring and reused_selection_kv_lens is not None and (indexer_type != "shared" or self.phase != "decode"
                or any(q != 1 for q in q_lens) or not isinstance(reused_selection_kv_lens, tuple)
                or len(reused_selection_kv_lens) != len(kv_lens)
                or any(type(old) is not int or not 0 < old <= current
                    for old, current in zip(reused_selection_kv_lens, kv_lens))):
            raise ValueError("DSA reused selection requires shared q1 and explicit prior causal KV lengths")
        self.reused_selection_kv_lens = reused_selection_kv_lens
        if type(pcp_source) is not bool:
            raise TypeError("PCP sparse source flag must be boolean")
        if (model.model_type != "glm_moe_dsa" and not model.is_kimi_k31_pro
                or type(tp_size) is not int or tp_size < 1
                or model.num_attention_heads % tp_size
                or (not model.is_kimi_k31_pro and tp_size not in (1, 8) and not pcp_source
                    and model.weight_dtype != "bf16" and not is_glm_fp8_attention_model_scope(model, tp_size))
                or indexer_type not in ("full", "shared")
                or selection_source != "declared_causal_topk"):
            raise NotImplementedError(f"DSA sparse source requires valid local heads and explicit causal selection, "
                f"got TP={tp_size}, heads={model.num_attention_heads}, indexer={indexer_type}, selection={selection_source}")
        if not declaring and (not isinstance(kv_lens, tuple) or not kv_lens or any(
                type(length) is not int or length <= 0 for length in kv_lens)):
            raise ValueError("DSA sparse decode requires one positive context length per row")
        trace._check_tensor(cache)
        self.window_reference_spans = window_reference_spans
        if window_tokens is None:
            if window_reference_spans is not None:
                raise ValueError("window span descriptors belong only to the conditional local window")
            trace._check_tensor(topk_buffer)
        elif (type(window_tokens) is not int or window_tokens <= 0 or indexer_type != "shared"
                or cache.dtype != "bf16" or topk_buffer is not None or num_speculative_tokens
                or reused_selection_kv_lens is not None):
            raise ValueError("conditional loop window requires its own causal BF16 cache without sparse index input")
        if window_tokens is not None:
            # The local second pass receives a separate dense BF16 view of
            # the live window union, not the global cache's block table.
            trace._check_tensor(window_reference_spans)
            if (window_reference_spans.dtype != "int32" or window_reference_spans.shape != (sum(q_lens), 2)
                    or not window_reference_spans.is_contiguous):
                raise ValueError("GLM window reference requires two contiguous INT32 fields per query")
            live_rows = sum(kv - max(0, kv - q + 1 - window_tokens)
                for q, kv in zip(q_lens, kv_lens, strict=True))
            if cache.shape[0] != live_rows or not cache.is_contiguous:
                raise ValueError("GLM local-window view must cover the packed request window unions")
        self.window_tokens = window_tokens
        if (len(cache.shape) != 2 or (cache.dtype, cache.shape[-1]) not in (
                    ("bf16", model.kv_lora_rank + model.qk_rope_head_dim), ("uint8", 656))
                or (topk_buffer is not None and (topk_buffer.dtype != "int32" or len(topk_buffer.shape) != 2
                    or topk_buffer.shape[-1] != model.index_topk or not declaring and topk_buffer.shape[0] < sum(q_lens)))):
            raise ValueError("DSA sparse decode requires BF16 latent cache and a shared INT32 top-k buffer")
        self.model, self.heads, self.kv_lens = model, model.num_attention_heads // tp_size, kv_lens
        self.q_lens = q_lens
        self.prefill_attention_source = prefill_attention_source
        if packed_index_capacity is not None and (
                type(packed_index_capacity) is not int or packed_index_capacity <= 1
                or not is_glm_fp8_attention_model_scope(model, tp_size)
                or num_speculative_tokens and not _dsa_sm90_k5_flattening(model, num_speculative_tokens)
                or type(packed_schedule_build) is not bool):
            raise ValueError("packed GLM sparse requires eager SM90 with supported head count and remap capacity")
        if packed_schedule_build is not None and (
                type(packed_schedule_build) is not bool or cache.dtype != "uint8" or self.heads > 64
                or model.model_type != "glm_moe_dsa" or model.weight_dtype != "fp8"
                or num_speculative_tokens and packed_index_capacity is None):
            raise ValueError("GLM Hopper packed sparse requires its declared FP8 source")
        separate_packed = packed_schedule_build is not None and self.heads in (32, 64)
        if (separate_packed and (type(packed_prefill_workspace) is not int or packed_prefill_workspace < max(kv_lens))
                or not separate_packed and packed_prefill_workspace is not None):
            raise ValueError("GLM separate packed prefill requires its actual BF16 workspace capacity")
        self.packed_prefill_workspace = packed_prefill_workspace
        self.pcp_source = pcp_source
        self.packed_schedule_build = packed_schedule_build
        self.packed_index_capacity = packed_index_capacity
        self.cache, self.topk_buffer, self.indexer_type = cache, topk_buffer, indexer_type
        self.source_block_size = source_block_size
        if source_block_size is not None and (
                type(source_block_size) is not int or source_block_size <= 0 or source_block_size % 16 or declaring
                or self.phase != "prefill" or prefill_attention_source != "force_sparse_mqa"
                or num_speculative_tokens or pcp_source or trace.mla_decode_layout is not None
                or window_tokens is not None or cache.dtype != "bf16" or not cache.is_contiguous
                or cache.shape[0] < sum(kv_lens)):
            raise ValueError("paged V32 BF16 sparse prefill requires complete contiguous latent rows")

    def project(self, layer, query, up, output, *, slots=None):
        """Project local heads only after merging the decode prefix."""
        layout = self.trace.mla_decode_layout
        if layout is not None:
            n = len(layout.decodes)
            latent = layout.latent_attention(layer, self, query.narrow(0, 0, n), slots)
            up(latent.transpose(0, 1), out=output.narrow(0, 0, n).view_as_shape(
                n, self.heads, self.model.v_head_dim).transpose(0, 1))
            if n == query.shape[0]:
                return
            rows = query.shape[0] - n
            latent = self._group(query.narrow(0, n, rows), self.q_lens[n:], self.kv_lens[n:],
                                 "prefill", offset=n)
            output = output.narrow(0, n, rows)
        else:
            latent = self(query)
        up(latent.transpose(0, 1), out=output.view_as_shape(
            output.shape[0], self.heads, self.model.v_head_dim).transpose(0, 1))

    def __call__(self, query, *, return_lse=False):
        model = self.model
        rows, padding = _dsa_query_extent(self.trace, self.q_lens)
        width = model.kv_lora_rank + model.qk_rope_head_dim
        if query.shape != (rows, self.heads, width) or query.dtype != "bf16":
            raise ValueError("DSA sparse decode consumes the concatenated BF16 latent/RoPE query")
        if self.packed_prefill_workspace is not None:
            num_decodes = self.phases.count("decode")
            if self.packed_index_capacity is not None and not self.pcp_source:
                # Only the leading, equally sized group can take the
                # separate SM90 decode path within its head-count threshold.
                first = self.q_lens[0]
                threshold = glm_sm90_decode_threshold(self.heads)
                num_decodes = 0
                if first <= threshold:
                    for q in self.q_lens:
                        if q != first:
                            break
                        num_decodes += 1
            if num_decodes < len(self.q_lens):
                if return_lse:
                    raise ValueError("GLM CP1 separate prefill does not return LSE")
                return self._packed_separate(query, num_decodes)
            return self._group(query, self.q_lens, self.kv_lens, "decode", return_lse=return_lse, padding=padding)
        if self.spec_decode and self.packed_index_capacity is None and not model.is_kimi_k31_pro:
            output = self.trace.tensor(self.trace.unique_name(self.name + ":latent"), (rows, 64, model.kv_lora_rank), "bf16")
            lse = self.trace.tensor(self.trace.unique_name(self.name + ":lse"), (rows, 64), "fp32")
            offset = 0
            for phase in ("decode", "prefill"):
                indexes = tuple(i for i, item in enumerate(self.phases) if item == phase)
                if not indexes:
                    continue
                queries = tuple(self.q_lens[i] for i in indexes)
                lengths = tuple(self.kv_lens[i] for i in indexes)
                tokens = sum(queries)
                self._group(query.narrow(0, offset, tokens), queries, lengths, phase,
                    output.narrow(0, offset, tokens), lse.narrow(0, offset, tokens), offset=offset)
                offset += tokens
            return output.narrow(1, 0, self.heads)
        return self._group(query, self.q_lens, self.kv_lens, self.phase, return_lse=return_lse, padding=padding)

    def _packed_separate(self, query, num_decodes):
        # vLLM keeps uniform decode on FP8 split-KV. Consecutive prefill request
        # spans share the BF16 workspace until the next native chunk.
        rows = query.shape[0]
        output = self.trace.tensor(self.trace.unique_name(self.name + ":separate-output"),
            (rows, self.heads, self.model.kv_lora_rank), "bf16")
        cursor = num_decodes
        offset = sum(self.q_lens[:cursor])
        copy = SymbolicCopy(self.trace, self.name + ":copy-result", self.pool_name)
        if cursor:
            decode = self._group(query.narrow(0, 0, offset), self.q_lens[:cursor],
                self.kv_lens[:cursor], "decode", separate_prefill=True)
            copy(decode, output.narrow(0, 0, offset), torch213_copy=True)
        while cursor < len(self.q_lens):
            start, cache_rows = cursor, 0
            while cursor < len(self.kv_lens) and cache_rows + self.kv_lens[cursor] <= self.packed_prefill_workspace:
                cache_rows += self.kv_lens[cursor]
                cursor += 1
            q_lens = self.q_lens[start:cursor]
            tokens = sum(q_lens)
            latent = self._group(query.narrow(0, offset, tokens), q_lens,
                self.kv_lens[start:cursor], "prefill", offset=offset, separate_prefill=True)
            # The 64-head prefill result may exceed the measured single-copy
            # domain. Keep its full read/write traffic and stream dependency.
            copy(latent, output.narrow(0, offset, tokens), torch213_copy=self.heads == 32,
                contiguous_dram_copy=self.heads == 64)
            offset += tokens
        return output

    def _group(self, query, q_lens, kv_lens, phase, output=None, lse=None, *,
               offset=0, return_lse=False, separate_prefill=False, padding=None, partition=None):
        heads = self.heads if partition is None else query.shape[1]
        model = self.model
        declaring = isinstance(q_lens, _DSASequence)
        rows = query.shape[0]
        flattening = {}
        remap = "vllm_index_remap"
        if declaring:
            if self.packed_index_capacity is not None:
                remap = q_lens.port("remap:" + self.indexer_type)
        elif self.packed_index_capacity is None:
            q_lens, kv_lens, _, flattening = _dsa_flattened_decode_metadata(
                model, q_lens, kv_lens, (phase,) * len(q_lens), self.num_speculative_tokens)
        else:
            # Only a decode-only native batch can use the index-group buffer.
            remap = ("vllm_index_remap_caller" if separate_prefill or self.pcp_source and phase != "decode" else
                _sparse_remap(q_lens, self.packed_index_capacity, self.heads, self.indexer_type,
                    self.reused_selection_kv_lens is not None))
        width = model.kv_lora_rank + model.qk_rope_head_dim
        spec_decode = q_lens.speculative if declaring else phase == "decode" and any(q > 1 for q in q_lens)
        topk_capacity = model.index_topk if self.window_tokens is None else self.window_tokens
        if declaring:
            port, batch = q_lens.port, q_lens.batch
            q_lens, kv_lens, longest, history = map(port, ("q", "kv", "query", "history"))
            selected, topk = port("selected"), port("selected_topk")
        else:
            selected = tuple(min(topk_capacity, length) for length in (
                kv_lens if self.reused_selection_kv_lens is None else self.reused_selection_kv_lens))
            batch, longest, history, topk = len(q_lens), max(q_lens), max(kv_lens), max(selected)
        packed_program = "sm90_fp8_flattened"
        if self.packed_prefill_workspace is not None:
            packed_program = "sm90_fp8_native_decode" if phase == "decode" else "sm90_fp8_bf16_prefill"
        block_size = self.source_block_size
        if block_size is not None:
            writer = self.trace._writers[self.topk_buffer.view.allocation_id]
            producer = self.trace._nodes[writer] if writer is not None else None
            if (partition is not None or producer is None or producer.variant != "dsa_indexer_prefill"
                    or not producer.attributes["score_backing_bound"]
                    or producer.attributes["source_block_size"] != block_size
                    or producer.attributes["q_lens"] != q_lens or producer.attributes["kv_lens"] != kv_lens
                    or producer.attributes["topk_capacity"] != topk_capacity):
                raise ValueError("paged V32 sparse prefill requires the current full indexer's top-k")
        elif model.weight_dtype == "fp8":
            block_size = 64
        # Index remapping belongs to the local metadata builder. The kernel
        # checks the gathered Q tile independently when resolving the launch.
        node = self.node(OperatorType.EAGER_ATTN, {"batch": batch, "q_len": longest, "kv_len": history,
            "num_query_heads": heads, "qk_head_dim": width, "v_head_dim": model.kv_lora_rank,
            "dtype_bytes": 2, "topk": topk}, "bf16", "dsa_sparse_" + phase, {
                "source_component": "kimi_k31_sparse_mla" if model.is_kimi_k31_pro else "vllm_0_30_symbolic_dsa_sparse",
                "causal": True,
                "source_query_strides_bytes": query.view.strides_bytes,
                "source_query_offset_bytes": query.view.offset_bytes,
                "indexer_type": self.indexer_type, "kv_layout": "mla", "kv_dist": "uniform",
                "q_lens": q_lens, "kv_lens": kv_lens,
                "selected_kv_lens": selected, **({} if padding is None else padding),
                "topk_capacity": topk_capacity, "topk_index_dtype": "int32",
                "selection_cardinality_source": "declared_causal_topk", "symbolic_workspace_complete": False,
                **({"mathematical_program": "bf16_latent_specdecode_v1", "num_speculative_tokens": self.num_speculative_tokens,
                    "decode_threshold": self.num_speculative_tokens + 1}
                    if spec_decode and phase == "decode" and self.num_speculative_tokens else
                    {"mathematical_program": "bf16_latent_reused_topk_v1", "reused_selection_kv_lens": self.reused_selection_kv_lens}
                    if self.reused_selection_kv_lens is not None else
                    {"mathematical_program": "bf16_latent_force_mqa_v1", "prefill_attention_source": (
                        "force_sparse_mqa" if separate_prefill else self.prefill_attention_source)}
                    if phase != "decode" else {}),
                **({"loop_window_tokens": self.window_tokens,
                    "sparse_tile_model": "sm90_bf16_causal_window_reference"} if self.window_tokens is not None
                    else {"sparse_tile_model": "kimi_k31_single_tile_remap_bf16_core_reference"} if model.is_kimi_k31_pro and self.cache.dtype == "bf16"
                    else _bf16_sparse_source_fields(query, block_size) if self.cache.dtype == "bf16"
                    else {"mla_cache_dtype": "fp8_ds_mla",
                        **({"packed_sparse_program": packed_program,
                            "packed_sparse_remap": remap,
                            **({"packed_local_query_heads": self.heads} if heads != self.heads else {}),
                            "packed_schedule_build": self.packed_schedule_build}
                            if self.packed_schedule_build is not None else {})}), **flattening,
                "backend_index_conversion_bound": (block_size is not None or model.is_kimi_k31_pro)
                    and (not spec_decode or self.packed_index_capacity is not None) and self.window_tokens is None,
                "backend_ignored_return_bound": block_size is not None
                    and (not spec_decode or self.packed_index_capacity is not None) and self.window_tokens is None})
        if partition is not None:
            node = node.with_attributes({**node.attributes, **partition})
        inputs = (query, self.cache)
        if self.window_reference_spans is not None:
            inputs += (self.window_reference_spans,)
        if self.topk_buffer is not None:
            topk = (self.topk_buffer if self.topk_buffer.shape[0] == rows and offset == 0
                else self.topk_buffer.narrow(0, offset, rows))
            writer = self.trace._writers[topk.view.allocation_id]
            if self.source_block_size is not None:
                self.trace._complete_producer_view(topk)
            node = node.with_attributes({**node.attributes,
                "source_topk_allocation_id": topk.view.allocation_id,
                "source_topk_input_writer": writer})
            inputs += (topk,)
        if output is not None:
            self.trace.call(node, inputs, shape=output.shape, dtype=output.dtype,
                out=output, writes=(lse,))
            return output
        # FlashMLA returns views of the padded output and LSE allocations.
        # DCP can gather more heads than the local query buffer contains.
        padded_heads = -(-heads // self.query_alignment) * self.query_alignment
        output, lse = self.trace.call_outputs(node, inputs, outputs=(
            ("latent", (rows, padded_heads, model.kv_lora_rank), "bf16"),
            ("lse", (rows, padded_heads), "fp32")))
        latent = output.narrow(1, 0, heads)
        if return_lse:
            return latent, lse.narrow(1, 0, heads).transpose(0, 1)
        return latent


class SymbolicV4QKVNorm(SymbolicOperator):
    """Fused two-output RMSNorm over split q-lora/KV views, no input copy."""

    def __init__(self, trace, name, pool_name, model):
        super().__init__(trace, name, pool_name)
        if model.model_type not in ("deepseek_v4", "deepseek_v41"):
            raise NotImplementedError("fused Q/KV symbolic norm requires the V4 source widths")
        self.model = model

    def __call__(self, projection):
        model, rows = self.model, projection.shape[0]
        if projection.shape != (rows, model.q_lora_rank + model.head_dim) or projection.dtype != "bf16":
            raise ValueError("V4 Q/KV norm input must be the fused BF16 projection")
        qr, kv = projection.split((model.q_lora_rank, model.head_dim), dim=-1)
        node = self.node(OperatorType.NORM, {"rows": rows, "q_hidden": model.q_lora_rank,
            "kv_hidden": model.head_dim}, "bf16", "dsv4_q_kv_rmsnorm", {
                "source_component": "vllm_0_30_symbolic_v4_qkv_norm",
                "epsilon": model.target_semantics.rms_norm_eps})
        qr, kv = self.trace.call_outputs(node, (qr, kv), outputs=(
            ("qr", (rows, model.q_lora_rank), "bf16"), ("kv", (rows, model.head_dim), "bf16")))
        return qr, None, kv


class SymbolicV4InverseRope(SymbolicOperator):
    """SM90 inverse-RoPE/FP8 quant outputs with source transpose/scale views."""

    def __init__(self, trace, name, pool_name, model, *, tp_size, bf16_output=False):
        super().__init__(trace, name, pool_name)
        if not _v4_source_block_geometry(model, tp_size, expert_parallel=True):
            raise NotImplementedError("V4 inverse-RoPE source requires whole SM90 output groups")
        self.model, self.tp_size = model, tp_size
        self.bf16_output = bf16_output

    def __call__(self, o, positions, rotary_cache):
        model, rows = self.model, o.shape[0]
        heads = model.num_attention_heads // self.tp_size
        groups = model.o_groups // self.tp_size
        width = model.num_attention_heads // model.o_groups * model.head_dim
        if (o.shape != (rows, heads, model.head_dim) or o.dtype != "bf16"
                or positions.shape != (rows,) or positions.dtype != "int64"
                or len(rotary_cache.shape) != 2 or rotary_cache.shape[-1] != model.qk_rope_head_dim
                or rotary_cache.dtype != "fp32"):
            raise ValueError("V4 inverse-RoPE requires BF16 heads, INT64 positions and FP32 source RoPE cache")
        aligned, blocks = -(-rows // 4) * 4, width // 128
        node = self.node(OperatorType.VECTOR, {"elements": rows * heads * model.head_dim,
            "seq_len": rows, "num_query_heads": heads, "head_dim": model.head_dim,
            "rope_dim": model.qk_rope_head_dim}, "bf16" if self.bf16_output else "fp8", "dsv4_inv_rope_fp8_quant", {
                "source_component": "vllm_0_30_symbolic_v4_inverse_rope", "quant_group_size": 128})
        if self.bf16_output:
            # CUDA deep_gemm_fp8_o_proj chooses quantize=False for preconverted BF16 wo_a.
            # The empty FP32 scale handle carries no data and is unused by torch.bmm.
            values = self.trace.call(node, (o, positions, rotary_cache), shape=(groups, rows, width), dtype="bf16")
            transposed = values.transpose(0, 1)
            self.trace._transposed_row_axes[values.view.view_id] = 1, 0
            self.trace._transposed_row_axes[transposed.view.view_id] = 0, 1
            return transposed, None
        values, scales = self.trace.call_outputs(node, (o, positions, rotary_cache), outputs=(
            ("values", (groups, rows, width), "fp8"), ("scales", (groups, blocks, aligned), "fp32")))
        # Source buffers are group-major, returned as token-major transpose
        # views. Padding rows retain their storage and receive explicit zeros.
        values = self.trace.alias(values, self.trace.unique_name(self.name + ":value-view"),
            shape=(rows, groups, width), strides_bytes=(width, rows * width, 1))
        scales = self.trace.alias(scales, self.trace.unique_name(self.name + ":scale-view"),
            shape=(rows, groups, blocks), strides_bytes=(4, blocks * aligned * 4, aligned * 4))
        return values, scales


class SymbolicV4GroupedOutput(SymbolicOperator):
    """fp8_einsum('bhr,hdr->bhd') with fresh interleaved BF16 output."""

    def __init__(self, trace, name, pool_name, model, *, tp_size, bf16_output=False):
        super().__init__(trace, name, pool_name)
        if not _v4_source_block_geometry(model, tp_size, expert_parallel=True):
            raise NotImplementedError("V4 FP8 grouped output source requires whole SM90 output groups")
        self.model, self.tp_size = model, tp_size
        self.bf16_output = bf16_output

    def __call__(self, values, scales):
        model, rows = self.model, values.shape[0]
        groups = model.o_groups // self.tp_size
        width = model.num_attention_heads // model.o_groups * model.head_dim
        if self.bf16_output:
            if (scales is not None or values.dtype != "bf16" or values.shape != (rows, groups, width)
                    or values.view.strides_bytes != (width * 2, rows * width * 2, 2)):
                raise ValueError("H200 BF16 wo_a requires the group-major inverse-RoPE backing")
            rank = model.o_lora_rank
            weight = self.trace.parameter_view(self.name + ":bf16-weight", (groups, rank, width), "bf16")
            self.trace.parameter_view(self.name + ":retained-e8m0-scales", (groups, rank, width // 32), "uint8")
            output = self.trace.tensor(self.trace.unique_name(self.name + ":z"), (rows, groups, rank), "bf16")
            # Descriptors follow torch.bmm(A.transpose(0,1), B.transpose(1,2), out=Z.transpose(0,1)).
            a = values.transpose(0, 1)
            b = self.trace.transposed_parameter_view(weight, 1, 2)
            c = output.transpose(0, 1)
            self.trace._transposed_row_axes[a.view.view_id] = 1, 0
            self.trace._transposed_row_axes[c.view.view_id] = 1, None
            views = tuple(bmm_operand_view(self.trace, view) for view in (a.view, b, c.view))
            node = self.node(OperatorType.LINEAR, {"b": groups, "m": rows, "n": rank, "k": width},
                "bf16", "batched_gemm", {"source_component": "symbolic_batched_linear",
                    "source_bmm_contiguous_operands": False, "bmm_operand_views": views,
                    "batch_layout": "strided", "a_batch_stride_elements": rows * width,
                    "b_batch_stride_elements": rank * width, "c_batch_stride_elements": rank,
                    "weight_dtype": "bf16", "weight_group_size": 0, "has_bias": False})
            self.trace.call(node, (a,), shape=c.shape, dtype="bf16", out=c, parameters=(b,))
            return output
        if (values.shape != (rows, groups, width) or values.dtype != "fp8"
                or scales.shape != (rows, groups, width // 128) or scales.dtype != "fp32"):
            raise ValueError("V4 grouped output requires its FP8 values and FP32 scale views")
        node = self.node(OperatorType.LINEAR, {"b": groups, "m": rows,
            "n": model.o_lora_rank, "k": width}, "bf16", "batched_gemm", {
                "source_component": "vllm_0_30_symbolic_v4_grouped_output",
                "batch_layout": "einsum_bhr_hdr_bhd", "a_batch_stride_elements": rows * width,
                "b_batch_stride_elements": width * model.o_lora_rank,
                "c_batch_stride_elements": model.o_lora_rank,
                "has_bias": False, "weight_dtype": "fp8", "weight_group_size": model.weight_group_size or 128})
        return self.trace.call(node, (values, scales), shape=(rows, groups, model.o_lora_rank), dtype="bf16")


class SymbolicV4RoutedExperts(SymbolicOperator):
    """BF16/MXFP4 modular expert call with explicit routing and ownership.

    The existing owner prices its logical Marlin program. An explicit workspace
    binds the BF16 arena; a declared SM count also describes alignment, locks
    and the serial FP32 scratch requests. Allocation extents are not traffic
    or proof of a loaded provider or complete worker capacity.
    """

    def __init__(self, trace, name, pool_name, model, *, tp_size, resolution, invocation_id, workspace=None,
                 source_multiprocessors=None, expert_parallel_size=1, expert_rank=0, expert_tp_size=None, valid_tokens=None):
        from .traced_forward import ForwardWorkspace
        from .runtime_inputs import ExpertRoutingResolution
        super().__init__(trace, name, pool_name)
        if (not _v4_source_block_geometry(model, tp_size, expert_parallel=expert_parallel_size > 1)
                or not isinstance(resolution, ExpertRoutingResolution)):
            raise NotImplementedError("symbolic V4 routed experts require whole-block TP/EP and explicit normalized routing")
        expert_tp = (1 if expert_parallel_size > 1 else tp_size) if expert_tp_size is None else expert_tp_size
        if (type(expert_parallel_size) is not int or expert_parallel_size < 1
                or type(expert_rank) is not int or not 0 <= expert_rank < expert_parallel_size
                or type(expert_tp) is not int or expert_tp < 1
                or expert_parallel_size > 1 and expert_tp != 1
                or model.moe_intermediate_size % expert_tp or model.moe_intermediate_size // expert_tp % 32):
            raise ValueError("V4 expert source requires whole intermediate shards and a valid linear owner")
        self.model, self.tp_size, self.resolution, self.invocation_id = model, tp_size, resolution, invocation_id
        self.expert_parallel_size, self.expert_rank, self.expert_tp_size = expert_parallel_size, expert_rank, expert_tp
        from .expert_execution import expert_frame
        frame = expert_frame()
        if frame is None:
            self.owned_experts = linear_expert_partition(model.num_experts, expert_parallel_size, expert_rank)
        else:
            shard = frame.shard(trace, resolution)
            self.owned_experts = shard.layout.expert_ids
            self.invocation_id = resolution.routing_provenance["moe_invocation_id"]
            self.expert_parallel_size, self.expert_rank = len(shard.participants), shard.owner
            self.expert_tp_size = shard.layout.expert_tensor_degree
        self.logical_intermediate = model.moe_intermediate_size // self.expert_tp_size
        # Mxfp4MoEMethod.maybe_roundup_sizes delegates to the Marlin oracle:
        # local intermediate rounds to128; checkpoint scale groups stay32.
        self.storage_intermediate = -(-self.logical_intermediate // 128) * 128
        self.intermediate = self.storage_intermediate
        if valid_tokens is not None and (type(valid_tokens) is not int or valid_tokens < 0):
            raise ValueError("V4 expert valid tokens require an explicit nonnegative count")
        self.valid_tokens = valid_tokens
        if workspace is not None and (not isinstance(workspace, ForwardWorkspace) or workspace.trace is not trace):
            raise ValueError("V4 expert workspace must belong to this physical-rank source trace")
        self.workspace = workspace
        if source_multiprocessors is not None and (type(source_multiprocessors) is not int or source_multiprocessors <= 0):
            raise ValueError("Marlin source temporaries need an explicit positive integer SM specification")
        self.source_multiprocessors = source_multiprocessors

    def _alignment_storage(self, node, routes, experts, block, capacity):
        sorted_ids = self.trace.tensor(node.node_id + ":sorted-token-ids", (capacity,), "int32")
        expert_ids = self.trace.tensor(node.node_id + ":expert-ids", (-(-capacity // block),), "int32")
        self.trace._marlin_storage[sorted_ids.view.view_id] = ("moe_capacity", node.node_id)
        self.trace._marlin_storage[expert_ids.view.view_id] = ("moe_expert_blocks", node.node_id)
        padded = self.trace.tensor(node.node_id + ":num-tokens-post-padded", (1,), "int32")
        if not (routes < 1024 and experts <= 64):
            # moe_align_block_size owns cumsum only through its two CUDA calls.
            cumsum = self.trace.tensor(node.node_id + ":alignment-cumsum", (experts + 1,), "int32")
        self.trace.checkpoint(node.node_id + ":alignment-complete")
        return (sorted_ids, expert_ids, padded), capacity

    @staticmethod
    def scratch_elements(columns, sorted_capacity, block, multiprocessors):
        # Host new_empty request from moe_wna16_marlin_gemm: max_thread_n=256,
        # four CTAs per SM, and the M8 path doubles the request after min().
        elements = min(columns * sorted_capacity, multiprocessors * 4 * block * 256)
        return elements * (2 if block == 8 else 1)

    def _matrix_scratch_storage(self, node, stage, columns, sorted_capacity, block):
        elements = self.scratch_elements(columns, sorted_capacity, block, self.source_multiprocessors)
        partial = self.trace.tensor(node.node_id + ":" + stage + ":fp32-reduce", (elements,), "fp32")
        self.trace._marlin_storage[partial.view.view_id] = ("moe_fp32", node.node_id, columns)
        self.trace.checkpoint(node.node_id + ":" + stage + ":consume")
        # Ordinary helper scope releases partial before the next matrix call.

    @staticmethod
    def arena_ports(workspace, rows, hidden, width):
        common = max(rows * 6 * max(width, hidden), rows * hidden)
        return workspace.get_simultaneous(((common,), "bf16"),
            ((rows * 6 * max(2 * width, hidden),), "bf16"))

    @staticmethod
    def arena_views(trace, name, scratch, rows, hidden, width):
        cache_views = ()
        if scratch:
            common_view, gate_view = scratch
            cache_views = tuple(trace.alias(base, name + ":" + role,
                shape=shape, strides_bytes=(shape[-1] * 2, 2), offset_bytes=base.view.offset_bytes)
                for role, base, shape in (("gate_up", gate_view, (rows * 6, 2 * width)),
                    ("weighted_expert_output", gate_view, (rows * 6, hidden)),
                    ("activated", common_view, (rows * 6, width)),
                    ("provisional_fused_out", common_view, (rows, hidden))))
        if cache_views:
            activation_input = trace.alias(cache_views[0], name + ":activation-input",
                shape=(rows * 6, 2 * width), strides_bytes=(4 * width, 2), offset_bytes=cache_views[0].view.offset_bytes)
            reduction_input = trace.alias(cache_views[1], name + ":reduction-input",
                    shape=(rows, 6, hidden), strides_bytes=(12 * hidden, 2 * hidden, 2), offset_bytes=cache_views[1].view.offset_bytes)
        return cache_views

    def _matrix_program_storage(self, node, scratch, rows, hidden, width, capacity, block):
        # Locks belong to _fused_marlin_moe, which returns before outer moe_sum.
        locks = self.trace.tensor(node.node_id + ":locks", (self.source_multiprocessors * 4,), "int32")
        self.trace.checkpoint(node.node_id + ":locks-zeroed")
        cache_views = self.arena_views(self.trace, node.node_id, scratch, rows, hidden, width)
        self._matrix_scratch_storage(node, "w13", 2 * width, capacity, block)
        self.trace.checkpoint(node.node_id + ":activation-complete")
        self._matrix_scratch_storage(node, "w2", hidden, capacity, block)
        return tuple(view.view.view_id for view in cache_views)

    def __call__(self, x, topk_weights, topk_ids):
        model, rows = self.model, x.shape[0]
        if (x.shape != (rows, model.hidden_size) or x.dtype != "bf16"
                or topk_weights.shape != (rows, 6) or topk_weights.dtype != "fp32"
                or topk_ids.shape != (rows, 6) or topk_ids.dtype != "int32"):
            raise ValueError("modular Marlin expert inputs disagree with the typed source contract")
        from .runtime_inputs import _routing_node_snapshot
        counts = self.resolution.tokens_per_expert
        valid = rows if self.valid_tokens is None else self.valid_tokens
        if valid > rows or len(counts) != model.num_experts or sum(counts) != valid * 6:
            raise ValueError("explicit routing histogram must conserve all top6 assignments")
        owned = self.owned_experts
        owned_count = len(owned)
        node = self.node(OperatorType.FUSED_MOE, {"tokens": rows, "experts": model.num_experts,
            "topk": 6, "hidden": model.hidden_size, "intermediate": self.intermediate},
            "bf16", "full", {"source_component": "vllm_0_30_symbolic_v4_marlin",
                "expert_parallel_size": self.expert_parallel_size, "expert_rank": self.expert_rank, "owned_experts": owned,
                "tokens_per_expert": counts, "local_tokens_per_expert": tuple(counts[index] for index in owned),
                "source_expert_tensor_parallel_size": self.expert_tp_size,
                "source_logical_intermediate": self.logical_intermediate,
                "source_marlin_padding_columns": self.storage_intermediate - self.logical_intermediate,
                **({"source_valid_tokens": valid, "source_padding_routing": "hash_topk_masked_ids_minus_one"}
                    if self.valid_tokens is not None else {}),
                "expert_placement_strategy": "linear", "moe_invocation_id": self.invocation_id,
                "output_is_reduced": False, "routed_scaling_factor": model.routed_scaling_factor,
                "routed_weight_dtype": "mxfp4", "weight_group_size": 32, "swiglu_limit": model.swiglu_limit,
                "routing_provenance": _routing_node_snapshot(self.resolution.routing_provenance),
                "symbolic_workspace_complete": False,
                "symbolic_modular_arena_bound": self.workspace is not None,
                "symbolic_marlin_multiprocessors": self.source_multiprocessors})
        if not owned:
            return self.trace.call(node, (x, topk_weights, topk_ids), shape=x.shape, dtype=x.dtype)
        # FusedMoEKernel.apply allocates output before _prepare/_allocate_buffers.
        output = self.trace.tensor(node.node_id, x.shape, x.dtype)
        scratch = ()
        h, n = model.hidden_size, self.storage_intermediate
        if self.workspace is not None:
            self.workspace.record("marlin", node.node_id, h, n, self.source_multiprocessors is not None)
            scratch = self.arena_ports(self.workspace, rows, h, n)
        private = ()
        cache_view_ids = ()
        if self.source_multiprocessors is not None:
            from astermind.engine.compute.uni3sim.src.kernel.launch_config.dsv4_marlin import marlin_alignment_geometry
            topk = node.shape["topk"]
            block, capacity = marlin_alignment_geometry(rows, topk, model.num_experts, owned_count)
            aligned, capacity = self._alignment_storage(node, rows * topk, model.num_experts, block, capacity)
            cache_view_ids = self._matrix_program_storage(node, scratch, rows, h, n, capacity, block)
            self.trace.checkpoint(node.node_id + ":reduction-complete")
            private = aligned
        node = node.with_attributes({**node.attributes,
            "symbolic_marlin_arena_views": cache_view_ids})
        return self.trace.call(node, (x, topk_weights, topk_ids), shape=x.shape, dtype=x.dtype,
            out=output, writes=(*scratch, *private))


class SymbolicV4Compressor(SymbolicOperator):
    """V4 save-partial then finish, with explicit cache objects and CPU lengths.

    State slots/pages are caller-declared logical arenas. Their existence does
    not bind a native allocator, cross-layer page sharing or actual state
    values. Forward returns None, as the source mutates its two caches.
    """

    def __init__(self, trace, name, pool_name, *, head_dim, compress_ratio, q_lens, kv_lens,
                 state_cache, kv_cache, graph_runtime_mode, slot_mapping, dummy_run=False,
                 record_bytes=None, source_v41=False):
        super().__init__(trace, name, pool_name)
        if type(source_v41) is not bool:
            raise TypeError("V4.1 compressor source marker must be boolean")
        self.source_v41 = source_v41
        if record_bytes is None:
            record_bytes = 584 if head_dim == 512 else 132
        if ((head_dim, compress_ratio) not in ((512, 4), (512, 128), (128, 4), (512, 1), (512, 2))
                or (compress_ratio in (1, 2) and record_bytes != 584)
                or (compress_ratio not in (1, 2) and record_bytes != (584 if head_dim == 512 else 132))):
            raise NotImplementedError("symbolic V4 compressor requires a declared V4/V4.1 source geometry")
        if (not isinstance(q_lens, tuple) or not isinstance(kv_lens, tuple) or not q_lens
                or len(q_lens) != len(kv_lens)
                or any(type(q) is not int or type(kv) is not int or q <= 0 or kv < q
                    for q, kv in zip(q_lens, kv_lens, strict=True))):
            raise ValueError("compressor requires aligned explicit positive query/context lengths")
        if graph_runtime_mode not in ("NONE", "PIECEWISE", "FULL"):
            raise ValueError("compressor requires an explicit graph runtime mode")
        coff = 2 if compress_ratio == 4 else 1
        if state_cache is not None:
            trace._check_tensor(state_cache)
        trace._check_tensor(kv_cache)
        if (compress_ratio == 1 and state_cache is not None
                or compress_ratio != 1 and (state_cache is None or state_cache.dtype != "fp32"
                    or state_cache.shape[-1] != 2 * coff * head_dim)
                or kv_cache.dtype != "uint8" or kv_cache.shape[-1] != record_bytes):
            raise ValueError("compressor requires its FP32 partial and compressed cache layouts")
        if type(dummy_run) is not bool:
            raise TypeError('V4 dummy compressor requires an explicit boolean')
        slot_capacity = prod(kv_cache.shape[:-1]) if state_cache is None else prod(state_cache.shape[:-1])
        if (not isinstance(slot_mapping, tuple) or len(slot_mapping) != sum(q_lens)
                or any(type(slot) is not int or (slot!=-1 if dummy_run else not 0<=slot<slot_capacity) for slot in slot_mapping)):
            raise NotImplementedError("symbolic compressor requires explicit valid partial-state slots")
        self.dummy_run=dummy_run
        self.record_bytes = record_bytes
        self.head_dim, self.ratio, self.coff = head_dim, compress_ratio, coff
        self.q_lens, self.kv_lens = q_lens, kv_lens
        self.state_cache, self.kv_cache = state_cache, kv_cache
        self.graph_runtime_mode = graph_runtime_mode
        self.slot_mapping = slot_mapping
        self.save = SymbolicOperator(trace, name + ":save-partial", pool_name)
        self.finish = SymbolicOperator(trace, name + ":finish", pool_name)

    def __call__(self, kv_score, positions, rotary_cache):
        rows = sum(self.q_lens)
        width = self.coff * self.head_dim
        input_width = self.head_dim if self.state_cache is None else 2 * width
        if (kv_score.shape != (rows, input_width) or kv_score.dtype != "fp32"
                or positions.shape != (rows,) or positions.dtype != "int64"
                or len(rotary_cache.shape) != 2 or rotary_cache.shape[-1] != 64 or rotary_cache.dtype != "fp32"):
            raise ValueError("compressor source requires FP32 projected KV/score and RoPE cache with INT64 positions")
        kv = kv_score if self.state_cache is None else kv_score.split((width, width), dim=-1)[0]
        partial_bytes = 2 * width * 4
        node = self.save.node(OperatorType.KV_UPDATE,
            {"elements": rows * partial_bytes, "seq_len": rows,
             "state_bytes": partial_bytes, "dtype_bytes": 4}, "fp32", "dsv4_compressor_state_cache", {
                "source_component": "vllm_0_30_symbolic_v4_compressor",
                "cache_layout": "paged_dsv4_compressor_state", "cache_write_semantics": "all_PAD_no_store" if self.dummy_run else "append",
                "symbolic_slot_mapping": self.slot_mapping,
                "source_dummy_run":self.dummy_run,"cache_write_valid_rows":0 if self.dummy_run else rows,
                "slot_mapping_scope": "declared_logical_pool_not_native_physical_pages"})
        if self.state_cache is not None and not self.source_v41:
            if self.dummy_run:
                self.trace.call_effect(node, (kv, kv_score.split((width, width), dim=-1)[1], positions))
            else:
                self.trace.call(node, (kv, kv_score.split((width, width), dim=-1)[1], positions),
                    shape=self.state_cache.shape, dtype="fp32", out=self.state_cache)
        old_lens = tuple(kv - q for q, kv in zip(self.q_lens, self.kv_lens, strict=True))
        # _get_c128_boundary: any(start %128 + query >=128). CPU lengths
        # are explicit here, so this source branch never guesses a boundary.
        states = sum(new // self.ratio - old // self.ratio for old, new in zip(old_lens, self.kv_lens, strict=True))
        if self.ratio == 128 and self.graph_runtime_mode != "FULL" and states == 0:
            return None
        if self.dummy_run:
            # Dummy positions are all zero and partial slots all PAD. C4's
            # finish launch still occurs, but no lane reads/writes cache.
            if self.ratio==128:
                raise NotImplementedError('V4 dummy C128 boundary execution needs its explicit positions')
            node=self.finish.node(OperatorType.KV_UPDATE,{'elements':0,'seq_len':rows,'compress_ratio':self.ratio,
                'state_bytes':584 if self.head_dim==512 else 132,'dtype_bytes':1},'uint8','dsv4_compressed_state_cache',{
                'source_component':'vllm_0_30_symbolic_v4_compressor','source_dummy_run':True,
                'cache_write_valid_rows':0,'cache_write_semantics':'all_PAD_no_store'})
            self.trace.call_effect(node,(positions,rotary_cache))
            return None
        record_bytes = self.record_bytes
        node = self.finish.node(OperatorType.KV_UPDATE,
            {"elements": states * record_bytes, "seq_len": rows, "compress_ratio": self.ratio,
             "state_bytes": record_bytes, "dtype_bytes": 1}, "uint8", "dsv4_compressed_state_cache", {
                "source_component": "vllm_0_30_symbolic_v4_compressor",
                "cache_layout": "paged_dsv4_compressed", "cache_write_semantics": "append",
                "quantization": ("mxfp8_ds_mla" if self.record_bytes == 528 else
                    "fp8_ds_mla" if self.head_dim == 512 else "fp8_e4m3_with_ue8m0_scale"),
                "state_old_lens": old_lens, "state_new_lens": self.kv_lens})
        if self.ratio == 128:
            # SparseAttnCompressC128Block8Kernel.__call__ allocates a fresh
            # FP32[num_actual,512], including non-boundary rows. Its store
            # consumer reads completed rows, then this source scope releases it.
            from dataclasses import replace
            compress_node = replace(node, node_id=node.node_id + ":compress", dtype="fp32",
                shape={**node.shape, "elements": states * 512, "dtype_bytes": 4},
                attributes={**node.attributes, "finish_stage": "compress"})
            compressed = self.trace.call(compress_node, (self.state_cache, positions),
                shape=(rows, 512), dtype="fp32")
            store_node = node.with_attributes({**node.attributes, "finish_stage": "store"}, node_id=node.node_id + ":store")
            self.trace.call(store_node, (compressed, positions, rotary_cache),
                shape=self.kv_cache.shape, dtype="uint8", out=self.kv_cache)
            return None
        if self.source_v41:
            # Fused save/compress/norm writes the tail of each C2 request
            # and the closed groups' BF16 latents in a single launch.
            ring = self.state_cache
            ring_rows = 0 if ring is None else ring.shape[1]
            if self.head_dim != 512 or self.ratio not in (1, 2) or self.dummy_run:
                raise ValueError("V4.1 fused compressor needs all-valid C1/C2 rows of width 512")
            saved_slots = []
            if ring is not None:
                end = 0
                for length in self.q_lens:
                    end += length
                    saved_slots.extend(self.slot_mapping[end - min(length, ring_rows):end])
            latent_node = self.finish.node(OperatorType.VECTOR,
                {"elements": rows * self.head_dim, "rows": rows, "hidden": self.head_dim,
                 "batch": len(self.q_lens), "compress_ratio": self.ratio}, "bf16", "dsv41_save_compress_norm", {
                    "source_component": "vllm_0_30_v41_compressor_latent",
                    "state_old_lens": old_lens, "state_new_lens": self.kv_lens,
                    "ring_rows": ring_rows, "source_dummy_run": False,
                    "symbolic_slot_mapping": tuple(saved_slots), "cache_write_valid_rows": len(saved_slots)})
            weight = self.trace.parameter_view(self.name + ":norm-weight", (self.head_dim,), "bf16")
            latent = self.trace.call(latent_node,
                (kv_score, positions) if ring is None else (kv_score, positions, ring),
                shape=(rows, self.head_dim), dtype="bf16", writes=() if ring is None else (ring,),
                parameters=(weight,))
            store_node = node.with_attributes({**node.attributes, "finish_stage": "store"},
                node_id=node.node_id + ":store")
            self.trace.call(store_node, (latent, positions, rotary_cache),
                shape=self.kv_cache.shape, dtype="uint8", out=self.kv_cache)
            return latent
        self.trace.call(node, (kv if self.state_cache is None else self.state_cache, positions, rotary_cache),
            shape=self.kv_cache.shape, dtype="uint8", out=self.kv_cache)
        return None


class SymbolicV4KVInsert(SymbolicOperator):
    """Fused query norm/RoPE and UINT8 SWA insert, fresh padded BF16 Q."""

    def __init__(self, trace, name, pool_name, model, *, tp_size, cache, slot_mapping, slot_tensor=None,
            masked_dspark_context=False, physical_query_rows=None, dummy_run=False, distinct_rope_positions=None):
        super().__init__(trace, name, pool_name)
        trace._check_tensor(cache)
        if (not _v4_source_block_geometry(model, tp_size, expert_parallel=True)
                or cache.dtype != "uint8" or cache.shape[-1] != model.dsv4_cache_record_bytes):
            raise NotImplementedError("symbolic V4 insert requires legal TP and the fp8_ds_mla SWA cache")
        if (type(masked_dspark_context) is not bool or masked_dspark_context and not model.is_dspark_draft):
            raise ValueError("masked context insert is restricted to explicit DSpark context updates")
        if type(dummy_run) is not bool:
            raise TypeError('V4 dummy Q/KV insert requires an explicit boolean')
        if (not isinstance(slot_mapping, tuple) or not slot_mapping
                or dummy_run and any(slot!=-1 for slot in slot_mapping)
                or any(type(slot) is not int or not (-1 if masked_dspark_context or dummy_run else 0) <= slot < prod(cache.shape[:-1])
                    for slot in slot_mapping)):
            raise NotImplementedError("symbolic V4 insert requires explicit valid SWA slots")
        self.masked_dspark_context = masked_dspark_context
        self.dummy_run=dummy_run
        if slot_tensor is not None:
            trace._check_tensor(slot_tensor)
            if slot_tensor.shape != (len(slot_mapping),) or slot_tensor.dtype != "int64":
                raise ValueError("V4 insert slot port requires the actual INT64 metadata tensor")
        self.slot_tensor = slot_tensor
        if physical_query_rows is None:
            physical_query_rows = len(slot_mapping)
        if (type(physical_query_rows) is not int or physical_query_rows < len(slot_mapping)
                or physical_query_rows != len(slot_mapping)
                and (not model.is_dspark_draft or slot_tensor is None or masked_dspark_context)):
            raise ValueError("DP-padded Q requires DSpark's actual active slot port and explicit physical rows")
        self.query_rows = physical_query_rows
        if distinct_rope_positions is not None and (model.model_type != "deepseek_v41"
                or type(distinct_rope_positions) is not int or not 1 <= distinct_rope_positions <= physical_query_rows):
            raise ValueError("V4.1 RoPE position count must fit its scheduled input rows")
        self.position_count = distinct_rope_positions
        self.model, self.tp_size, self.cache, self.slots = model, tp_size, cache, slot_mapping

    def __call__(self, q, kv, positions, rotary_cache):
        model, rows = self.model, self.query_rows
        heads = model.num_attention_heads // self.tp_size
        padded = 64 if heads <= 64 else 128
        if (q.shape != (rows, heads, model.head_dim) or q.dtype != "bf16"
                or kv.shape != (rows, model.head_dim) or kv.dtype != "bf16"
                or positions.shape != (rows,) or positions.dtype != "int64"
                or len(rotary_cache.shape) != 2 or rotary_cache.shape[-1] != model.qk_rope_head_dim
                or rotary_cache.dtype != "fp32"):
            raise ValueError("V4 insert requires source Q/KV, INT64 positions and FP32 RoPE cache")
        node = self.node(OperatorType.KV_UPDATE, {"elements": (rows * heads + (0 if self.dummy_run else len(self.slots))) * model.head_dim,
            "seq_len": rows, "num_query_heads": heads, "padded_query_heads": padded,
            "head_dim": model.head_dim, "rope_dim": model.qk_rope_head_dim,
            "cache_token_bytes": model.dsv4_cache_record_bytes},
            "bf16", "dsv4_qnorm_rope_kv_insert", {
                "source_component": ("vllm_0_30_v41_swa_insert" if model.model_type == "deepseek_v41"
                    else "vllm_0_30_symbolic_v4_swa_insert"),
                "cache_layout": "paged_dsv4_swa", "cache_write_semantics": ("all_PAD_no_store" if self.dummy_run else
                    "masked_target_context_overwrite" if self.masked_dspark_context else "append"),
                "quantization": "mxfp8_ds_mla" if model.dsv4_cache_record_bytes == 528 else "fp8_ds_mla",
                "slot_mapping_all_valid": -1 not in self.slots,
                **({"distinct_rope_positions": self.position_count} if self.position_count is not None else {}),
                "masked_dspark_context": self.masked_dspark_context,
                "source_dummy_run":self.dummy_run,
                "query_physical_rows": rows, "cache_insert_rows": len(self.slots),
                "dp_padding_KV_insert_skipped": rows > len(self.slots),
                "cache_write_valid_rows": sum(slot >= 0 for slot in self.slots),
                "symbolic_slot_mapping": self.slots,
                "slot_mapping_scope": "declared_logical_pool_not_native_physical_pages"})
        inputs = (q, kv, positions, rotary_cache)
        if self.slot_tensor is not None:
            inputs += (self.slot_tensor,)
        return self.trace.call(node, inputs,
            shape=(rows, padded, model.head_dim), dtype="bf16", writes=() if self.dummy_run else (self.cache,))


class SymbolicV4ShortTopK(SymbolicOperator):
    def __init__(self, trace, name, pool_name, buffer, *, compress_ratio=4):
        super().__init__(trace, name, pool_name)
        trace._check_tensor(buffer)
        if len(buffer.shape) != 2 or buffer.dtype != "int32":
            raise ValueError("V4 short-context source requires the persistent INT32 top-k buffer")
        if type(compress_ratio) is not int or compress_ratio <= 0:
            raise ValueError("short-context top-k requires a positive compression ratio")
        self.buffer = buffer
        self.compress_ratio = compress_ratio

    def __call__(self, positions, *, controls=()):
        rows = positions.shape[0]
        if positions.shape != (rows,) or positions.dtype != "int64" or rows > self.buffer.shape[0]:
            raise ValueError("short-context source positions must fit the top-k buffer")
        output = self.buffer.narrow(0, 0, rows)
        self.trace._active_prefix_views.add(output.view.view_id)
        node = self.node(OperatorType.VECTOR, {"elements": rows * output.shape[-1],
            "seq_len": rows, "topk_capacity": output.shape[-1],
            "compress_ratio": self.compress_ratio},
            "int32", "dsv4_short_context_topk", {
                "source_component": "vllm_0_30_symbolic_v4_short_topk", "position_bytes": 8})
        return self.trace.call(node, (positions,), shape=output.shape, dtype="int32", out=output, controls=controls)


class SymbolicV4IndexerQuery(SymbolicOperator):
    """Source fused RoPE/FP8 Q with the quantization scale folded into weights."""

    def __init__(self, trace, name, pool_name, model, *, indexer_q_backend=None):
        super().__init__(trace, name, pool_name)
        if model.model_type not in ("deepseek_v4", "deepseek_v41") or model.index_head_dim != 128:
            raise NotImplementedError("V4 FP8 indexer query requires its128-wide source heads")
        if indexer_q_backend not in (None, "vllm_0_30_cuda_distribution_cutedsl", "vllm_0_30_cuda_distribution_triton"):
            raise ValueError("V4 indexer query requires a declared CUDA provider")
        self.model = model
        self.indexer_q_backend = indexer_q_backend

    def __call__(self, q, weights, positions, rotary_cache):
        model, rows = self.model, q.shape[0]
        if (q.shape != (rows, model.index_n_heads, model.index_head_dim) or q.dtype != "bf16"
                or weights.shape != (rows, model.index_n_heads) or weights.dtype != "bf16"
                or positions.shape != (rows,) or positions.dtype != "int64"
                or rotary_cache.dtype != "fp32" or rotary_cache.shape[-1] != model.qk_rope_head_dim):
            raise ValueError("V4 indexer query requires BF16 Q/weights, INT64 positions and FP32 RoPE")
        profile = {}
        if model.model_type == "deepseek_v41" or self.indexer_q_backend is not None:
            if (not q.is_contiguous or not weights.is_contiguous or q.view.offset_bytes % 16
                    or weights.view.offset_bytes % 16 or not positions.is_contiguous or not rotary_cache.is_contiguous):
                raise NotImplementedError("V4 indexer Q requires contiguous aligned reference operands")
            # vLLM v0.30 requirements/cuda.txt pins nvidia-cutlass-dsl[cu13]==4.7.1.
            # This identifies the simulated CUDA distribution, independent of the simulation host.
            profile["indexer_q_backend"] = (self.indexer_q_backend if self.indexer_q_backend is not None
                else "vllm_0_30_cuda_distribution_cutedsl")
        node = self.node(OperatorType.VECTOR, {"elements": rows * model.index_n_heads * model.index_head_dim,
            "seq_len": rows, "num_query_heads": model.index_n_heads,
            "head_dim": model.index_head_dim, "rope_dim": model.qk_rope_head_dim},
            "bf16", "dsv4_indexer_q_rope_quant", {
                "source_component": "vllm_0_30_symbolic_v4_indexer_query", "q_scale_folded_into_weights": True, **profile})
        return self.trace.call_outputs(node, (q, weights, positions, rotary_cache), outputs=(
            ("q_fp8", q.shape, "fp8"), ("weights", weights.shape, "fp32")))


class SymbolicV4ScoredTopK(SymbolicOperator):
    """CP1 score/selector call, with an explicit output-cardinality domain.

    The existing predictor supplies its useful mathematical/byte baseline.
    The optional source manager binds the FP8/UINT8 prefill gather arena and
    common CUDA/auto decode-selector workspace request. Score backing,
    private refinement scratch and integer selection service remain
    unbound. The declared output has min(K, causal completed states) distinct
    nonnegative indices; this is caller input, not a conclusion from lengths,
    finite logits, checkpoint weights, or an installed selector's behavior.
    """

    def __init__(self, trace, name, pool_name, model, buffer, cache, *, q_lens, kv_lens,
                 request_phases, selection_source, workspace=None, source_max_model_len=None,
                 compress_ratio=4, candidate_buffer=None, candidate_mode=None):
        super().__init__(trace, name, pool_name)
        if (candidate_mode is None) != (candidate_buffer is None) or candidate_mode not in (None, "write", "mask"):
            raise ValueError("candidate mode requires its actual buffer and a writer or consumer")
        if candidate_buffer is not None:
            trace._check_tensor(candidate_buffer)
            if candidate_buffer.shape != (buffer.shape[0], 2048) or candidate_buffer.dtype != "int32":
                raise ValueError("candidate stage requires 2048 INT32 candidate IDs per token")
        self.candidate_mode, self.candidate_buffer = candidate_mode, candidate_buffer
        if compress_ratio not in (1, 2, 4):
            raise ValueError("scored indexer requires C1, C2 or C4")
        self.compress_ratio = compress_ratio
        if selection_source != "declared_causal_topk":
            raise NotImplementedError("scored C4 requires an explicit selected-cardinality declaration")
        if (not isinstance(q_lens, tuple) or not q_lens or not isinstance(kv_lens, tuple)
                or not isinstance(request_phases, tuple) or len(q_lens) != len(kv_lens)
                or len(q_lens) != len(request_phases)
                or any(type(q) is not int or type(kv) is not int or q <= 0 or kv < q
                    for q, kv in zip(q_lens, kv_lens, strict=True))
                or any(phase not in ("decode", "prefill") for phase in request_phases)
                or tuple(sorted(request_phases, key=lambda phase: phase == "prefill")) != request_phases):
            raise ValueError("scored C4 requires complete source-packed query/context/phase metadata")
        trace._check_tensor(buffer)
        trace._check_tensor(cache)
        if (buffer.dtype != "int32" or buffer.shape[-1] != model.index_topk or buffer.shape[0] < sum(q_lens)
                or cache.dtype != "uint8" or cache.shape[-1] != model.index_head_dim + 4):
            raise ValueError("V4 scored indexer requires typed shared top-k and packed indexer cache")
        self.model, self.buffer, self.cache = model, buffer, cache
        self.q_lens, self.kv_lens, self.phases = q_lens, kv_lens, request_phases
        if source_max_model_len is not None and (type(source_max_model_len) is not int
                or not max(kv_lens) <= source_max_model_len <= model.max_position_embeddings):
            raise ValueError("V4 indexer maximum length must cover the declared contexts")
        if workspace is not None:
            if not isinstance(workspace, ForwardWorkspace) or workspace.trace is not trace:
                raise ValueError("V4 indexer workspace must belong to this physical-rank source trace")
            if (type(source_max_model_len) is not int
                    or not max(kv_lens) <= source_max_model_len <= model.max_position_embeddings):
                raise ValueError("V4 indexer workspace needs an explicit maximum length covering the contexts")
        self.workspace, self.max_model_len = workspace, source_max_model_len

    def __call__(self, q, weights, *, controls=()):
        model, rows = self.model, sum(self.q_lens)
        if (q.shape != (rows, model.index_n_heads, model.index_head_dim) or q.dtype != "fp8"
                or weights.shape != (rows, model.index_n_heads) or weights.dtype != "fp32"):
            raise ValueError("V4 scored indexer requires prepared FP8 Q and folded FP32 weights")
        decode_rows = sum(n for n, phase in zip(self.q_lens, self.phases, strict=True) if phase == "decode")
        # sparse_attn_indexer keeps these full gather buffers (and its last
        # chunk views) alive through the subsequent decode branch. Locals,
        # rather than module attributes, release them at this call's return.
        gather_views, scale_fp32 = (), None
        shared_clear = None
        shared_prefix = (self.buffer.narrow(0, 0, rows)
            if decode_rows and decode_rows < rows else None)
        if shared_prefix is not None:
            self.trace._active_prefix_views.add(shared_prefix.view.view_id)
        for phase in ("prefill", "decode"):
            indices = tuple(i for i, value in enumerate(self.phases) if value == phase)
            if not indices:
                continue
            queries, lengths = tuple(self.q_lens[i] for i in indices), tuple(self.kv_lens[i] for i in indices)
            count, offset = sum(queries), decode_rows if phase == "prefill" else 0
            output = self.buffer.phase_rows(phase, offset, count)
            gather_request = None
            if phase == "prefill" and self.workspace is not None:
                # DeepseekV4Indexer.max_total_seq_len is source helper
                # get_max_prefill_buffer_size(config)//4 = max_model_len*40//4.
                # The wrapper reserves that capacity, not active KV rows.
                gather_views, scale_fp32, gather_request = _fp8_indexer_gather_workspace(
                    self.trace, self.workspace, self.name, max_model_len=self.max_model_len,
                    head_dim=model.index_head_dim, compress_ratio=self.compress_ratio)
            node = self.node(OperatorType.EAGER_ATTN, {"batch": len(indices), "q_len": max(queries),
                "kv_len": max(lengths), "num_query_heads": model.index_n_heads,
                "head_dim": model.index_head_dim, "topk": min(model.index_topk, max(lengths) // self.compress_ratio),
                "compress_ratio": self.compress_ratio, "dtype_bytes": 4}, "int32", "dsv4_indexer_" + phase, {
                    "source_component": "vllm_0_30_symbolic_v4_scored_indexer", "causal": True,
                    "cache_layout": "paged_mla_indexer", "cache_quantization": "fp8_e4m3_with_ue8m0_scale",
                    "q_lens": queries, "kv_lens": lengths, "request_phases": (phase,) * len(indices),
                    "score_accumulator_dtype": "fp32", "score_function": "weighted_dot_product_topk",
                    "topk_capacity": model.index_topk, "topk_index_dtype": "int32", "topk_sentinel": -1,
                    "symbolic_workspace_complete": False, "score_backing_bound": False,
                    "symbolic_prefill_gather_workspace": gather_request,
                    "selection_cardinality_source": "declared_causal_topk"})
            if shared_prefix is not None and phase == "prefill":
                shared_clear = {"owner_node_id": node.node_id,
                    "view_id": shared_prefix.view.view_id, "rows": rows}
            candidates = None
            if model.model_type == "deepseek_v41":
                if self.max_model_len is None:
                    raise ValueError("V4.1 scored indexer requires the configured maximum model length")
                ratio = self.compress_ratio
                width = (self.max_model_len // ratio if phase == "decode" else sum(kv // ratio for kv in lengths))
                # Keep one logical clear and dependency on the complete output.
                # Lowering partitions the current step, including rebound lengths.
                node = node.with_attributes({**node.attributes, "v41_logits_width": width,
                    **({"v41_prefill_max_model_len": self.max_model_len} if phase == "prefill" else {})})
            if self.candidate_mode is not None:
                candidates = self.candidate_buffer.phase_rows(phase, offset, count)
                node = node.with_attributes({**node.attributes, "candidate_mode": self.candidate_mode,
                    "candidate_width": node.attributes["v41_logits_width"], "candidate_output_columns": candidates.shape[1]})
            node = node.with_attributes({**node.attributes,
                "symbolic_shared_topk_clear": shared_clear,
                "symbolic_topk_token_range": (offset, offset + count)})
            empty = phase == "prefill" and all(length // self.compress_ratio == 0 for length in lengths)
            selector_views, selector_request = (), None
            if phase == "decode" and self.workspace is not None and model.index_topk in (512, 1024, 2048):
                # vLLM0.30 SparseIndexerTopk auto on the declared CUDA source:
                # cooperative (if eligible) and otherwise persistent both
                # request RADIX_TOPK_WORKSPACE_SIZE. No score stride or actual
                # backend is selected to infer this common allocation.
                selector = ((1024 * 1024,), "uint8")
                self.workspace.record("selector", selector)
                selector_views = self.workspace.get_simultaneous(selector)
                selector_request = {"view_id": selector_views[0].view.view_id,
                    "configured_backend": "auto", "possible_backends": (("cooperative", "persistent")
                        if count <= 64 else ("persistent",))}
            node = node.with_attributes({**node.attributes,
                "symbolic_decode_selector_workspace": selector_request,
                "symbolic_score_logical_shape": ((count, self.max_model_len // self.compress_ratio)
                    if phase == "decode" and self.max_model_len is not None else None)})
            inputs = (() if empty else
                (q.phase_rows(phase, offset, count), weights.phase_rows(phase, offset, count), self.cache))
            if candidates is not None and self.candidate_mode == "mask" and not empty:
                inputs += (candidates,)
            self.trace.call(node, inputs, shape=output.shape, dtype="int32", out=output,
                writes=((candidates,) if candidates is not None and self.candidate_mode == "write" and not empty else ())
                    + ((shared_prefix,) if shared_prefix is not None and phase == "prefill" else ())
                    + (gather_views if phase == "prefill" and not empty else ()) + selector_views,
                controls=(*controls, q, weights, self.cache) if empty else controls)
        return None


class SymbolicV41IndexKStore(SymbolicOperator):
    def __init__(self, trace, name, pool_name, cache, *, compress_ratio, q_lens, kv_lens,
                 norm_weight_name, epsilon):
        super().__init__(trace, name, pool_name)
        trace._check_tensor(cache)
        if cache.dtype != "uint8" or cache.shape[-1] != 132:
            raise ValueError("V4.1 H200 indexer K cache requires packed FP8/scale rows")
        if compress_ratio not in (1, 2):
            raise ValueError("V4.1 indexer K cache requires C1 or C2")
        if epsilon is None or epsilon <= 0:
            raise ValueError("V4.1 index K requires its source RMSNorm epsilon")
        self.norm_weight_name, self.epsilon = norm_weight_name, epsilon
        self.cache, self.compress_ratio = cache, compress_ratio
        self.old_lens = tuple(kv - q for q, kv in zip(q_lens, kv_lens, strict=True))
        self.new_lens = kv_lens

    def __call__(self, values, positions, rotary_cache, *, controls=()):
        rows = values.shape[0]
        if (values.shape != (rows, 128) or values.dtype != "bf16"
                or positions.shape != (rows,) or positions.dtype != "int64"
                or not values.is_contiguous or rotary_cache.dtype != "fp32"
                or rotary_cache.shape[-1] != 64):
            raise ValueError("V4.1 index K production requires BF16 rows and INT64 positions")
        states = sum(new // self.compress_ratio - old // self.compress_ratio
            for old, new in zip(self.old_lens, self.new_lens, strict=True))
        node = self.node(OperatorType.KV_UPDATE, {
            "elements": states * 132, "seq_len": rows,
            "compress_ratio": self.compress_ratio, "state_bytes": 132,
            "dtype_bytes": 1}, "uint8", "dsv4_compressed_state_cache", {
                "source_component": "vllm_0_30_v41_index_k_store", "epsilon": self.epsilon,
                "cache_layout": "paged_dsv4_compressed",
                "cache_write_semantics": "append",
                "quantization": "fp8_e4m3_with_ue8m0_scale",
                "state_old_lens": self.old_lens, "state_new_lens": self.new_lens})
        weight = self.trace.parameter_view(self.norm_weight_name, (128,), "bf16")
        self.trace.call(node, (values, positions, rotary_cache), parameters=(weight,),
            shape=self.cache.shape, dtype="uint8", out=self.cache, controls=controls)


def v4_prefill_workspace(workspace, name, model, queries, chunks, topk, max_batched_tokens):
    """Keep the last chunk's write ports stable when the number of chunks changes."""
    combined = -(-(topk + model.window_size) // 128) * 128
    requests, views = [], ()
    trace = workspace.trace
    for ordinal, (start, end, maximum_compressed, width) in enumerate(chunks):
        ports = (((end - start, width, model.head_dim), "bf16"),
            ((max_batched_tokens, combined), "int32"), ((max_batched_tokens,), "int32"))
        # The previous tuple and its aliases are live through the next allocation.
        prefix = f"{name}:prefill-scratch:{len(chunks) - 1 - ordinal}"
        views = workspace.get_simultaneous(*ports, port_prefix=prefix)
        active_rows = sum(queries[start:end])
        def alias(port, role, shape, strides):
            return trace.alias(port, trace.unique_name(prefix + ":" + role),
                shape=shape, strides_bytes=strides, offset_bytes=port.view.offset_bytes)
        indices = alias(views[1], "indices", (active_rows, combined), views[1].view.strides_bytes)
        active_indices = alias(indices, "indices-3d", (active_rows, 1, combined), (combined * 4, combined * 4, 4))
        active_lengths = alias(views[2], "lengths", (active_rows,), (4,))
        gathered = alias(views[0], "gathered", ((end - start) * width, 1, model.head_dim),
            (2 * model.head_dim, 2 * model.head_dim, 2))
        requests.append({"request_range": (start, end), "compressed_width": maximum_compressed,
            "gathered_width": width, "ports": ports, "view_ids": tuple(view.view.view_id for view in views),
            "callee_view_ids": tuple(view.view.view_id for view in (gathered, active_indices, active_lengths))})
    return views, tuple(requests)


class SymbolicV4SparseAttention(SymbolicOperator):
    """Source FlashMLA wrapper over all-completed compressed states and SWA.

    Existing SPARSE_ATTN pricing includes prefill gathers/index materialization
    and decode index conversion. Source workspace-manager storage remains
    unbound; this is not a complete activation-memory or provider claim.
    """

    def __init__(self, trace, name, pool_name, model, *, compress_ratio, q_lens, kv_lens,
                 request_phases, swa_cache, compressed_cache, topk_buffer, c128_indices,
                 source_max_model_len, indexer_selection_source=None, workspace=None, source_max_batched_tokens=None,dummy_run=False,
                 build_decode_metadata=None, live_query_heads=None):
        super().__init__(trace, name, pool_name)
        if compress_ratio not in (0, 1, 2, 4, 128):
            raise ValueError("V4 sparse source requires a declared SWA/C1/C2/C4/C128 tier")
        if (not isinstance(q_lens, tuple) or not q_lens or not isinstance(kv_lens, tuple)
                or not isinstance(request_phases, tuple) or len(q_lens) != len(kv_lens)
                or len(q_lens) != len(request_phases)
                or any(type(q) is not int or type(kv) is not int or q <= 0 or kv < q
                    for q, kv in zip(q_lens, kv_lens, strict=True))
                or any(phase not in ("decode", "prefill") for phase in request_phases)):
            raise ValueError("V4 sparse source requires complete query/context/phase metadata")
        if tuple(sorted(request_phases, key=lambda phase: phase == "prefill")) != request_phases:
            raise ValueError("V4 source rows must pack decode requests before prefill")
        if type(source_max_model_len) is not int or not max(kv_lens) <= source_max_model_len <= model.max_position_embeddings:
            raise ValueError("V4 source maximum length must contain the declared contexts")
        compressed = compress_ratio > 1 or model.model_type == "deepseek_v41" and compressed_cache is not None
        long_indexed = (compress_ratio == 4 or model.model_type == "deepseek_v41" and compressed) \
            and max(kv_lens) // compress_ratio > model.index_topk
        if long_indexed and indexer_selection_source != "declared_causal_topk":
            raise NotImplementedError("long indexed V4 source requires an explicit selected-cardinality declaration")
        trace._check_tensor(swa_cache)
        if swa_cache.dtype != "uint8" or swa_cache.shape[-1] != model.dsv4_cache_record_bytes:
            raise ValueError("V4 sparse source requires the UINT8 SWA cache")
        if compressed:
            trace._check_tensor(compressed_cache)
            if compressed_cache.dtype != "uint8" or compressed_cache.shape[-1] != model.dsv4_cache_record_bytes:
                raise ValueError("V4 sparse source requires the UINT8 compressed cache")
        if compress_ratio == 4 or model.model_type == "deepseek_v41" and compressed:
            trace._check_tensor(topk_buffer)
            if topk_buffer.dtype != "int32" or topk_buffer.shape[-1] != model.index_topk or topk_buffer.shape[0] < sum(q_lens):
                raise ValueError("C4 attention requires the shared INT32 top-k buffer")
        if compress_ratio == 128:
            from .runtime_inputs import dsv4_c128_metadata_width
            capacity = dsv4_c128_metadata_width(max(kv_lens), source_max_model_len)
            if not isinstance(c128_indices, tuple) or len(c128_indices) != 2:
                raise ValueError("C128 source requires separate prefill/decode metadata input buffers")
            for phase, tensor in zip(("prefill", "decode"), c128_indices, strict=True):
                count = sum(q for q, p in zip(q_lens, request_phases, strict=True) if p == phase)
                if count:
                    trace._check_tensor(tensor)
                    if tensor.dtype != "int32" or tensor.shape != (count, capacity):
                        raise ValueError("C128 metadata input shape/dtype disagrees with source width")
        else:
            capacity = model.index_topk
        self.model, self.ratio, self.capacity = model, compress_ratio, capacity
        if (model.model_type == "deepseek_v41" or build_decode_metadata is not None) and type(build_decode_metadata) is not bool:
            raise ValueError("V4 sparse attention needs the local layer-type scheduler ownership")
        self.live_query_heads = live_query_heads
        self.build_decode_metadata = build_decode_metadata
        self.compressed = compressed
        if type(dummy_run) is not bool or dummy_run and (len(q_lens)!=1 or q_lens[0] not in ((5,) if model.is_dspark_draft else (1, 2, 6))
                or kv_lens!=tuple(q+1 if model.is_dspark_draft else q for q in q_lens) or request_phases!=('decode',)):
            raise ValueError('V4 dummy attention requires one declared uniform decode batch with no context')
        self.dummy_run=dummy_run
        self.q_lens, self.kv_lens, self.phases = q_lens, kv_lens, request_phases
        self.swa_cache, self.compressed_cache = swa_cache, compressed_cache
        self.topk_buffer, self.c128_indices = topk_buffer, c128_indices
        if workspace is not None:
            if not isinstance(workspace, ForwardWorkspace) or workspace.trace is not trace:
                raise ValueError("V4 prefill workspace must belong to this physical-rank source trace")
            if type(source_max_batched_tokens) is not int or source_max_batched_tokens < sum(q_lens):
                raise ValueError("V4 prefill workspace needs an explicit batch capacity covering all rows")
        self.workspace, self.max_batched_tokens = workspace, source_max_batched_tokens
        self.source_max_model_len = source_max_model_len
        self.selection = ("declared_causal_topk" if long_indexed else
            "all_completed_states" if compressed else "candidate_upper_bound")

    def _prefill_chunk_plan(self, queries, lengths):
        """sparse_swa.get_prefill_chunk_plan over the current view and arena bounds."""
        from .traced_models import _v4_prefill_chunks
        return _v4_prefill_chunks(self.model, self.ratio, self.compressed, queries, lengths,
            self.source_max_model_len, self.max_batched_tokens)

    def _prefill_workspace(self, queries, lengths):
        if self.workspace is None:
            return (), None
        self.workspace.record("prefill", self.name, self.ratio, self.compressed)
        return v4_prefill_workspace(self.workspace, self.name, self.model, queries,
            self._prefill_chunk_plan(queries, lengths), self.capacity if self.compressed else 0,
            self.max_batched_tokens)

    def __call__(self, q, positions, out, *, controls=()):
        model, rows = self.model, sum(self.q_lens)
        if (len(q.shape) != 3 or q.shape[0] != rows or q.shape[1] not in (64, 128)
                or q.shape[-1] != model.head_dim or q.dtype != "bf16"
                or out.shape != q.shape or out.dtype != "bf16"
                or positions.shape != (rows,) or positions.dtype != "int64"):
            raise ValueError("V4 sparse source requires padded BF16 Q/output and INT64 positions")
        if self.dummy_run:
            # The real metadata marks every PAD slot invalid. Its indexer
            # clears indices/lens, and FlashMLA launches with empty KV lists.
            index=self.node(OperatorType.VECTOR,{'elements':rows*self.model.window_size,'rows':rows},'int32',
                'dsv4_dummy_swa_indices',{'source_component':'vllm_0_30_symbolic_v4_sparse',
                    'source_dummy_run':True,'all_slot_mapping_PAD':True,'indices_fill':-1,'used_lengths_fill':0,
                    'tensor_iterator_source':'pytorch_2_13_sm90'})
            indices,lengths=self.trace.call_outputs(index,(positions,),outputs=(
                ('indices',(rows,1,self.model.window_size),'int32'),('used_lengths',(rows,),'int32')))
            node=self.node(OperatorType.EAGER_ATTN,{'batch':1,'q_len':rows,'kv_len':rows,
                'num_query_heads':q.shape[1],'qk_head_dim':model.head_dim,'v_head_dim':model.head_dim,
                'topk':0,'window_size':model.window_size,'compress_ratio':self.ratio,'dtype_bytes':2},'bf16','dsv4_sparse_decode',{
                    'source_component':'vllm_0_30_symbolic_v4_sparse','source_dummy_run':True,
                    'all_slot_mapping_PAD':True,'effective_KV_rows':0,'cache_read_bytes':0,
                    'output_value':0,'native_provider_bound':False,'complete_priced_request':False,
                    'tensor_iterator_source':'pytorch_2_13_sm90'})
            self.trace.call(node,(q,indices,lengths),shape=out.shape,dtype='bf16',out=out,controls=controls)
            return None
        decode_rows = sum(n for n, phase in zip(self.q_lens, self.phases, strict=True) if phase == "decode")
        for phase in ("prefill", "decode"):
            indices = tuple(i for i, p in enumerate(self.phases) if p == phase)
            if not indices:
                continue
            queries, lengths = tuple(self.q_lens[i] for i in indices), tuple(self.kv_lens[i] for i in indices)
            count, offset = sum(queries), decode_rows if phase == "prefill" else 0
            query, output = q.phase_rows(phase, offset, count), out.phase_rows(phase, offset, count)
            selected = (tuple(min(self.capacity, length // self.ratio) for length in lengths)
                if self.compressed else (0,) * len(lengths))
            inputs = (query, self.swa_cache)
            if self.compressed:
                inputs += (self.compressed_cache,)
            if self.ratio == 4 or self.model.model_type == "deepseek_v41" and self.compressed:
                inputs += (self.topk_buffer.phase_rows(phase, offset, count),)
            elif self.ratio == 128:
                inputs += (self.c128_indices[0 if phase == "prefill" else 1],)
            workspace_views, workspace_requests = (self._prefill_workspace(queries, lengths)
                if phase == "prefill" else ((), None))
            schedule = {}
            if self.build_decode_metadata is not None and model.dsv4_cache_record_bytes == 584:
                if phase == "prefill":
                    # Both v0.30 callers supply preallocated index outputs.
                    # A single request always fits one source workspace chunk.
                    if len(queries) == 1:
                        sizes = (1,)
                    elif self.max_batched_tokens is not None:
                        sizes = tuple(end - start for start, end, _, _ in self._prefill_chunk_plan(queries, lengths))
                    else:
                        raise ValueError("FlashMLA prefill chunks require the source batch capacity")
                    schedule.update(source_flashmla_schedule="bf16_sparse_prefill", source_flashmla_chunk_sizes=sizes)
                else:
                    schedule["source_flashmla_schedule"] = (
                        "build_current_context" if self.build_decode_metadata else "provided_current_context")
            node = self.node(OperatorType.EAGER_ATTN, {"batch": len(indices), "q_len": max(queries),
                "kv_len": max(lengths), "num_query_heads": q.shape[1], "qk_head_dim": model.head_dim,
                "v_head_dim": model.head_dim, "topk": max(selected), "window_size": model.window_size,
                "compress_ratio": self.ratio,
                "compressed_state_bytes": model.dsv4_cache_record_bytes,
                "swa_token_bytes": model.dsv4_cache_record_bytes,
                "dtype_bytes": 2}, "bf16", "dsv4_sparse_" + phase, {
                    "source_component": "vllm_0_30_symbolic_v4_sparse", "causal": True,
                    **schedule,
                    **({"live_query_heads": self.live_query_heads} if self.live_query_heads is not None else {}),
                    "compressed_tier": self.compressed,
                    "indexer_type": "shared", "kv_layout": "mla", "kv_dist": "uniform",
                    "q_lens": queries, "kv_lens": lengths, "selected_kv_lens": selected,
                    "swa_kv_lens": tuple(min(model.window_size, n) for n in lengths),
                    "topk_capacity": self.capacity, "topk_index_dtype": "int32",
                    # SWA has no compressed tier; its existing capacity
                    # contract is exactly zero, with no selected-ID ambiguity.
                    "compressed_selection": self.selection,
                    "symbolic_prefill_workspace_requests": workspace_requests,
                    "symbolic_workspace_complete": False})
            decode_buffers = ()
            if phase == "decode" and self.ratio == 4:
                # compute_global_topk_indices_and_lens allocates these two
                # tensors before FlashMLA consumes their views. Python locals
                # retain both until this source decode scope returns.
                global_topk = self.trace.tensor(node.node_id + ":decode-global-topk",
                    (count, self.capacity), "int32")
                topk_lens = self.trace.tensor(node.node_id + ":decode-topk-lens", (count,), "int32")
                decode_buffers = (global_topk, topk_lens)
                for tensor in decode_buffers:
                    self.trace._phase_slices[tensor.view.view_id] = ("decode_rows", None, 0)
            callee_views = {}
            if phase == "decode":
                callee_views = {"query": query.unsqueeze(1), "output": output.unsqueeze(1)}
                if self.ratio == 4:
                    callee_views["compressed_indices"] = global_topk.unsqueeze(1)
                elif self.ratio == 128:
                    callee_views["compressed_indices"] = self.c128_indices[1].unsqueeze(1)
            node = node.with_attributes({**node.attributes,
                "symbolic_decode_index_buffers": tuple(value.view.view_id for value in decode_buffers),
                "symbolic_decode_callee_views": {role: value.view.view_id for role, value in callee_views.items()}})
            self.trace.call(node, inputs, shape=output.shape, dtype="bf16", out=output,
                writes=(*workspace_views, *decode_buffers), controls=controls)
        return None


class SymbolicDSparkNoncausalSWA(SymbolicOperator):
    """Block-anchored prefix window plus every query, including future rows.

    Adapt sparse_swa.py ComputeDSparkNoncausalSWAIndicesKernel; logical slots
    are explicit declarations, not native block-table or provider evidence.
    """
    def __init__(self, trace, name, pool_name, model, *, q_lens, context_lens, cache,
            context_slots, query_slots, prepared_metadata=None,dummy_run=False):
        super().__init__(trace, name, pool_name)
        trace._check_tensor(cache)
        if (not model.is_dspark_draft or type(q_lens) is not tuple or type(context_lens) is not tuple
                or len(q_lens) != len(context_lens) or not q_lens
                or any(type(q) is not int or q != model.dspark_block_size for q in q_lens)
                or any(type(c) is not int or c < 1 for c in context_lens)
                or any(c + q > model.max_position_embeddings for c, q in zip(context_lens, q_lens, strict=True))
                or cache.dtype != "uint8" or len(cache.shape) != 2 or cache.shape[-1] != 584
                or cache.shape[0] < 128 or cache.shape[0] % 8):
            raise ValueError("DSpark attention requires complete all-valid query blocks and positive fresh context")
        if type(dummy_run) is not bool:
            raise TypeError('DSpark dummy SWA requires an explicit boolean')
        if (type(context_slots) is not tuple or type(query_slots) is not tuple
                or len(context_slots) != sum(context_lens) or len(query_slots) != sum(q_lens)
                or any(type(slot) is not int or (slot!=-1 if dummy_run else not 0<=slot<cache.shape[0]) for slot in context_slots + query_slots)
                or not dummy_run and len(set(context_slots + query_slots)) != len(context_slots) + len(query_slots)):
            raise ValueError("DSpark attention requires every distinct explicit valid context and query slot")
        self.dummy_run=dummy_run
        self.model, self.q_lens, self.context_lens, self.cache = model, q_lens, context_lens, cache
        self.index_width = -(-(model.window_size + model.dspark_block_size) // 64) * 64
        visible, cbase, qbase = [], 0, 0
        for context, query in zip(context_lens, q_lens, strict=True):
            visible.append(() if dummy_run else context_slots[cbase + max(context - model.window_size, 0):cbase + context]
                + query_slots[qbase:qbase + query])
            cbase += context
            qbase += query
        self.visible_slots = tuple(visible)
        self.prepared_metadata = () if prepared_metadata is None else prepared_metadata
        if dummy_run and (prepared_metadata is None or len(prepared_metadata)!=5):
            raise ValueError('DSpark dummy SWA requires actual prepared slot-validity metadata')
        if prepared_metadata is not None:
            if type(prepared_metadata) is not tuple or len(prepared_metadata) not in (3, 5):
                raise ValueError("DSpark prepared attention requires starts, lengths, table and optional mapping/validity pair")
            starts, lengths, table = prepared_metadata[:3]
            for value in prepared_metadata:
                trace._check_tensor(value)
            if (starts.shape != (len(q_lens) + 1,) or starts.dtype != "int32"
                    or lengths.shape != (len(q_lens),) or lengths.dtype != "int32"
                    or len(table.shape) != 2 or table.shape[0] != len(q_lens) or table.dtype != "int32"):
                raise ValueError("DSpark prepared attention metadata differs from its current request rows")
            if len(prepared_metadata) == 5:
                mapping, validity = prepared_metadata[3:]
                if (mapping.shape != (sum(q_lens),) or mapping.dtype != "int32"
                        or validity.shape != mapping.shape or validity.dtype != "bool"
                        or not mapping.is_contiguous or not validity.is_contiguous):
                    raise ValueError("DSpark prepared attention requires active INT32 request mapping and bool validity")

    def __call__(self, q, positions, output, *, controls=()):
        rows, model = sum(self.q_lens), self.model
        for value in (q, positions, output):
            self.trace._check_tensor(value)
        if (len(q.shape) != 3 or q.shape != output.shape or q.shape[0] < rows or q.shape[1] not in (64, 128)
                or q.dtype != "bf16" or output.dtype != "bf16"
                or q.shape[-1] != model.head_dim or positions.shape != (q.shape[0],) or positions.dtype != "int64"
                or q.shape[0] > rows and len(self.prepared_metadata) != 5
                or controls):
            raise ValueError("DSpark SWA requires padded BF16 queries/output and no compressed tier")
        physical_rows = q.shape[0]
        # FlashMLA consumes metadata.num_actual_tokens only. torch.empty's
        # DP tail remains unwritten, although the following O projection reads it.
        if physical_rows > rows:
            q, positions, output = q.narrow(0, 0, rows), positions.narrow(0, 0, rows), output.narrow(0, 0, rows)
        lengths = tuple(len(slots) for slots in self.visible_slots)
        attributes = {"source_component": "vllm_0_30_dspark_noncausal_swa",
            "causal": False, "q_lens": self.q_lens, "prefix_lens": self.context_lens,
            "visible_kv_lens": lengths, "visible_logical_slot_ids_by_request": self.visible_slots,
            "index_capacity": self.index_width, "future_query_keys_visible": True,
            "invalid_index_fill": -1, "slot_mapping_scope": "declared_logical_pool_not_native_physical_pages",
            "native_provider_bound": False, "prepared_query_lengths_and_table_bound": bool(self.prepared_metadata),
            "source_dummy_run":self.dummy_run,"effective_KV_rows":max(lengths),
            "dummy_output_zero":self.dummy_run,
            "physical_output_rows": physical_rows, "active_output_rows": rows,
            "unwritten_output_tail_rows": physical_rows - rows,
            "output_tail_initialization": "unwritten_torch_empty",
            "token_to_request_and_validity_metadata_bound": len(self.prepared_metadata) == 5}
        index_node = self.node(OperatorType.VECTOR, {"elements": rows * self.index_width,
            "rows": rows, "index_width": self.index_width}, "int32", "dspark_noncausal_swa_indices", attributes)
        indices, used = self.trace.call_outputs(index_node, (positions, *self.prepared_metadata), outputs=(
            ("indices", (rows, 1, self.index_width), "int32"), ("used_lens", (rows,), "int32")))
        node = self.node(OperatorType.EAGER_ATTN, {"batch": len(self.q_lens), "q_len": max(self.q_lens),
            "kv_len": max(c + n for c, n in zip(self.context_lens, self.q_lens, strict=True)),
            "num_query_heads": q.shape[1], "num_kv_heads": 1, "qk_head_dim": model.head_dim,
            "v_head_dim": model.head_dim, "window_size": model.window_size, "dtype_bytes": 2},
            "bf16", "dspark_noncausal_swa", attributes)
        self.trace.call(node, (q, indices, used) if self.dummy_run else (q, self.cache, indices, used),
            shape=output.shape, dtype="bf16", out=output)
        return None


class SymbolicV4AuxHiddenMean(SymbolicOperator):
    """Actual target auxiliary port: mhc_post(...).mean(dim=1), BF16."""

    def __call__(self, expanded):
        if expanded.dtype != "bf16" or len(expanded.shape) != 3 or not expanded.is_contiguous:
            raise ValueError("V4 auxiliary mean requires contiguous BF16 [rows,hc,hidden]")
        rows, streams, hidden = expanded.shape
        if rows <= 0 or streams <= 1 or hidden <= 0:
            raise ValueError("V4 auxiliary mean requires positive rows/hidden and multiple streams")
        node = self.node(OperatorType.VECTOR, {"elements": rows * streams * hidden,
            "rows": rows, "streams": streams, "hidden": hidden}, "bf16", "v4_aux_hidden_mean",
            {"operation": "torch_mean", "reduction_axis": 1, "output_elements": rows * hidden,
             "source_component": "vllm_0_30_v4_target_aux_mhc_mean", "source_projection_only": True})
        return self.trace.call(node, (expanded,), shape=(rows, hidden), dtype="bf16")


class SymbolicV41NgramHash(SymbolicOperator):
    """V2 stateless ordinary CUDA runner with its complete request lookback."""

    def __call__(self, input_ids, positions, lookback, *, query_lens, context_lens, vocab_size, controls=()):
        rows, requests = sum(query_lens), len(query_lens)
        if len(lookback.shape) != 2 or lookback.shape[0] < requests or lookback.shape[1] != 3:
            raise ValueError("V2 lookback must supply the three-token window for every active request")
        for tensor, shape, dtype in ((input_ids, (rows,), "int32"), (positions, (rows,), "int64"),
                (lookback, lookback.shape, "int32")):
            self.trace._check_tensor(tensor)
            if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous:
                raise ValueError("V4.1 stateless hash requires contiguous token inputs and a three-token lookback/request")
        if (requests != len(context_lens) or any(type(q) is not int or q < 1 for q in query_lens)
                or any(type(ctx) is not int or ctx < 0 for ctx in context_lens)):
            raise ValueError("V4.1 hash requires actual packed query lengths and cached context")
        def mask(name, operand):
            stage = SymbolicOperator(self.trace, self.name + ":" + name, self.pool_name)
            node = stage.node(OperatorType.ELEMENTWISE, {"elements": prod(operand.shape)}, "bool", "elementwise", {
                "operation": "unary", "reads": 1, "writes": 1, "engram_mask_stage": name,
                "source_component": "pytorch_2_13_v41_engram_mask"})
            return self.trace.call(node, (operand,), shape=operand.shape, dtype="bool")
        dead = mask("token_sentinel", input_ids)
        keep = mask("keep_tokens", dead)
        lookback_dead = mask("history_sentinel", lookback)
        starts = self.trace.tensor(self.trace.unique_name(self.name + ":query-start"), (requests + 1,), "int32")
        tables = tuple(self.trace.parameter_view(self.name + ":" + name, shape, dtype) for name, shape, dtype in (
            ("token-map", (vocab_size,), "int32"), ("multipliers", (2, 4), "int64"),
            ("primes", (2, 3, 8), "int64"), ("offsets", (2, 24), "int64")))
        node = self.node(OperatorType.ELEMENTWISE, {"elements": rows * 2 * 24}, "int32", "elementwise", {
            "operation": "unary", "reads": 1, "writes": 1, "source_component": "vllm_0_30_v41_ngram_hash",
            "ngram_sizes": (2, 3, 4), "hash_columns_per_table": 24, "engram_query_lens": query_lens,
            "engram_context_lens": context_lens})
        return self.trace.call(node, (input_ids, positions, starts, dead, lookback, lookback_dead),
            parameters=tables, shape=(rows, 2, 24), dtype="int32", controls=controls), keep


class SymbolicV41Engram(SymbolicOperator):
    def __init__(self, trace, name, pool_name, model, group, config, *,
                 table_index, max_batched_tokens, linear_source_profile,
                 persistent_buffers=None, external_lookup=False, sequence=None, device_resident=False):
        super().__init__(trace, name, pool_name)
        source = model.v41_semantics
        if table_index not in (0, 1):
            raise ValueError("V4.1 Engram requires two TP-sharded tables")
        self.model, self.group, self.config = model, group, config
        self.table_index = table_index
        tp_size = 1 if group is None else len(group.traces)
        if tp_size == 1:
            self.group = None
        self.sequence = sequence
        self.data_group = None if sequence is None else sequence.engram_group
        self.dp_size = 1 if self.data_group is None else len(self.data_group.traces)
        shards = tp_size * self.dp_size
        table_rows = -(-source.engram_num_embeddings[table_index] // tp_size)
        if sequence is not None:
            if (group is None or group is not sequence.group or group.traces[sequence.lane] is not trace
                    or self.data_group is not None and trace not in self.data_group.traces):
                raise ValueError("Engram sequence lookup requires its actual tensor and data groups")
            table_rows = sequence.table_rows[table_index]
        self.local_heads = source.engram_n_heads * (source.engram_max_ngram_size - 1) // shards
        self.head_dim = source.engram_head_dim
        self.max_batched_tokens = max_batched_tokens * self.dp_size
        if type(external_lookup) is not bool or type(device_resident) is not bool:
            raise TypeError("Engram table placement must be explicit")
        if device_resident and external_lookup:
            raise ValueError("Engram table cannot be both device-resident and external")
        if device_resident and sequence is None:
            from astermind.engine.compute.uni3sim.src.serving.parallelism.tp import v41_engram_host_rows_by_rank
            lane = 0 if self.group is None else self.group.traces.index(trace)
            table_rows = v41_engram_host_rows_by_rank(model, tp_size)[lane][table_index]
        self.table_domain = "dram" if device_resident else "ddr"
        self.external_lookup = external_lookup
        if external_lookup and tp_size != 1:
            raise ValueError("FPGA Engram requires rank-local GPU decode")
        if persistent_buffers is not None and (not isinstance(persistent_buffers, tuple)
                or len(persistent_buffers) != 2):
            raise ValueError("V4.1 Engram continuation requires its table and staging buffers")
        table, staging = (None, None) if persistent_buffers is None else persistent_buffers
        table_shape = (table_rows, self.head_dim + self.head_dim // 32)
        staging_shape = (self.max_batched_tokens, self.local_heads, self.head_dim)
        if external_lookup and table is not None:
            raise ValueError("FPGA Engram cannot also retain a host table")
        table_name = ":device-table" if device_resident else ":host-table"
        self.table = (None if external_lookup else trace.tensor(name + table_name, table_shape, "uint8",
            persistent=True, memory_domain=self.table_domain) if table is None else table)
        self.staging = (trace.tensor(name + ":staging", staging_shape,
            "bf16", persistent=True) if staging is None else staging)
        for tensor, shape, dtype in ((self.table, table_shape, "uint8"),
                (self.staging, staging_shape, "bf16")):
            if tensor is None and external_lookup:
                continue
            trace._check_tensor(tensor)
            if (tensor.shape != shape or tensor.dtype != dtype
                    or tensor.view.allocation_id not in trace._persistent_ids):
                raise ValueError("V4.1 Engram persistent buffer geometry or ownership changed")
        if self.table is not None and trace._allocations[self.table.view.allocation_id].memory_domain != self.table_domain:
            raise ValueError("V4.1 Engram table must retain its declared memory domain")
        self.wkv = SymbolicBlockFP8Linear(trace, name + ":wkv", pool_name,
            (source.engram_max_ngram_size - 1) * source.engram_n_heads * self.head_dim,
            (model.hc_mult + 1) * model.hidden_size, source_profile=linear_source_profile)
        self.staged = None

    def prepare(self, hash_ids, keep):
        if self.external_lookup:
            raise ValueError("FPGA Engram requires returned packed records")
        rows = hash_ids.shape[0]
        local_rows = rows if self.sequence is None else self.sequence.rows
        if rows != local_rows * self.dp_size or keep.dtype != "bool" or keep.shape != (local_rows,):
            raise ValueError("Engram gates consume their model-level keep mask")
        self.keep = keep
        if hash_ids.shape != (rows, 24) or hash_ids.dtype != "int32":
            raise ValueError("V4.1 Engram lookup requires 24 declared hash columns")
        if rows > self.max_batched_tokens:
            raise ValueError("V4.1 Engram staging exceeds its declared token capacity")
        staged = self.staging.narrow(0, 0, rows)
        self.trace._active_prefix_views.add(staged.view.view_id)
        read_bytes = rows * self.local_heads * (self.head_dim + self.head_dim // 32)
        if (hash_ids.view.strides_bytes[1] != 4 or rows > 1 and hash_ids.view.strides_bytes[0] != 48 * 4
                or self.head_dim != 256):
            raise ValueError("Engram background lookup requires its strided hash-table slice and 256-wide local heads")
        lookup = self.node(OperatorType.GATHER, {"elements": rows * self.local_heads * self.head_dim,
            "rows": rows * self.local_heads, "hidden": self.head_dim}, "bf16", "gather", {
            "engram_local_heads": self.local_heads, "engram_lookup_layout": "pure_text_hash_slice",
            "bytes": read_bytes,
            **({"source_component": "v41_device_engram_lookup", "device_record_bytes": self.head_dim + self.head_dim // 32}
                if self.table_domain == "dram" else {
                    "source_component": "vllm_0_30_v41_engram_uva_lookup", "host_table_memory_domain": "ddr",
                    "host_table_capacity_scope": "declared_upper_bound" if self.sequence is None else "owned_prime_buckets",
                    "host_record_bytes": self.head_dim + self.head_dim // 32}),
            "staged_value_bytes": 2 * self.head_dim,
            "engram_table_index": self.table_index})
        self.trace.call(lookup, (self.table, hash_ids), shape=staged.shape,
            dtype="bf16", out=staged)
        self.staged = staged

    def prepare_external(self, records, keep):
        rows = keep.shape[0]
        record_bytes = self.head_dim + self.head_dim // 32
        if (not self.external_lookup or records.dtype != "uint8" or keep.dtype != "bool"
                or rows > self.max_batched_tokens or records.shape != (rows * self.local_heads, record_bytes)):
            raise ValueError("FPGA Engram lookup does not match GPU staging")
        staged = self.staging.narrow(0, 0, rows)
        node = self.node(OperatorType.ELEMENTWISE, {"elements": prod(staged.shape)},
            "bf16", "elementwise", {"operation": "unary", "reads": 1, "writes": 1,
                "scenario_engram_unpack_read_bytes": prod(records.shape),
                "scenario_engram_unpack_write_bytes": prod(staged.shape) * 2})
        self.trace.call(node, (records,), shape=staged.shape, dtype="bf16", out=staged)
        self.keep, self.staged = keep, staged

    def _select_rows(self, rank_major, start, rows, name):
        """_engram_select_rows reads a rank-major window and zeroes the masked suffix."""
        ranks, source_rows, heads, dim = rank_major.shape
        active = max(0, min(rows, source_rows - start))
        selected = self.trace.tensor(self.trace.unique_name(self.name + ":" + name + "-output"),
            (rows, ranks * heads, dim), "bf16")
        if active:
            window = rank_major.narrow(1, start, active).transpose(0, 1)
            destination = selected.narrow(0, 0, active).view_as_shape(active, ranks, heads, dim)
            SymbolicCopy(self.trace, self.name + ":" + name, self.pool_name)(window, destination)
        if active < rows:
            SymbolicFillZero(self.trace, self.name + ":" + name + "-pad", self.pool_name)(
                selected.narrow(0, active, rows - active), controls=(rank_major,))
        return selected

    def inject(self, hidden_states):
        sequence = self.sequence
        rows, streams, hidden = hidden_states.shape
        full_rows = rows if sequence is None else sequence.rows
        if self.staged is None or self.staged.shape[0] != full_rows * self.dp_size:
            raise ValueError("V4.1 Engram injection requires prepared rows for the current batch")
        gathered = self.staged
        keep = self.keep
        if sequence is not None:
            if rows != sequence.shard_rows:
                raise ValueError("Engram sequence rows must match the local TP lane")
            if self.data_group is not None:
                dp_major = self.data_group.call(self.name + ":dp-head-all-gather", gathered,
                    pool_name=self.pool_name, config=self.config, inplace=False, dim=0, group_dimension="data",
                    output_shape=(self.dp_size, *gathered.shape), controls=(hidden_states,))
                offset = self.data_group.traces.index(self.trace) * full_rows
                gathered = self._select_rows(dp_major, offset, full_rows, "select-replica")
            rank_major = self.group.call(self.name + ":head-all-gather", gathered,
                pool_name=self.pool_name, config=self.config, inplace=False, dim=0,
                output_shape=(len(self.group.traces), *gathered.shape), controls=(hidden_states,))
            start = sequence.lane * rows
            gathered = self._select_rows(rank_major, start, rows, "select-rows")
            active = max(0, min(rows, full_rows - start))
            keep = self.keep.narrow(0, start, active) if active else None
        elif self.group is not None:
            # PyNccl gathers along storage dim 0. CUDA communicator then
            # moves the rank axis next to local heads and reshapes. A single
            # token remains contiguous, while multi-token inputs need a copy.
            ranks = len(self.group.traces)
            rank_major = self.group.call(self.name + ":head-all-gather", self.staged,
                pool_name=self.pool_name, config=self.config, inplace=False, dim=0,
                output_shape=(ranks, rows, self.local_heads, self.head_dim), controls=(hidden_states,))
            gathered = rank_major.transpose(0, 1)
            self.trace._transposed_row_axes[rank_major.view.view_id] = 1, 0
            self.trace._transposed_row_axes[gathered.view.view_id] = 0, 1
            if not gathered.is_contiguous:
                destination = self.trace.tensor(self.trace.unique_name(self.name + ":head-major-output"),
                    gathered.shape, gathered.dtype)
                gathered = SymbolicCopy(self.trace, self.name + ":reorder-heads", self.pool_name)(
                    gathered, destination, torch213_copy=True)
        kv, _ = self.wkv(gathered.view_as_shape(rows, -1),
            controls=(hidden_states,) if self.group is None else ())
        if (not hidden_states.is_contiguous or not kv.is_contiguous or kv.shape != (rows, (streams + 1) * hidden)
                or hidden_states.dtype != "bf16" or kv.dtype != "bf16"):
            raise ValueError("Engram gate requires contiguous hidden, per-stream keys and shared values")
        weights = tuple(self.trace.parameter_view(self.name + ":" + role, (streams, hidden), "bf16")
            for role in ("query-weight", "key-weight"))
        node = self.node(OperatorType.ELEMENTWISE,
            {"elements": rows * streams * hidden}, "bf16", "elementwise", {
                "operation": "unary", "reads": 1, "writes": 1,
                "source_component": "vllm_0_30_v41_engram_gate", "engram_width": hidden, "engram_streams": streams})
        # Padding still runs the full gate grid, but masked loads touch
        # neither K/V nor the mask beyond the valid prefix. Even an empty
        # lane must wait for WKV and mask production.
        if keep is None:
            operands, controls = (hidden_states,), (kv, self.keep)
        else:
            live_kv = kv if keep.shape[0] == rows else kv.narrow(0, 0, keep.shape[0])
            operands, controls = (hidden_states, live_kv, keep), ()
        return self.trace.call(node, operands, parameters=weights, controls=controls,
            shape=hidden_states.shape, dtype="bf16")


class SymbolicV41HCCollapse(SymbolicOperator):
    def __call__(self, expanded, pre_mix):
        self.trace._check_tensor(pre_mix)
        if expanded.dtype != "bf16" or len(expanded.shape) != 3 or not expanded.is_contiguous:
            raise ValueError("V4.1 HC collapse requires contiguous BF16 [rows,hc,hidden]")
        rows, streams, hidden = expanded.shape
        if pre_mix.shape != (rows, streams) or pre_mix.dtype != "fp32" or not pre_mix.is_contiguous:
            raise ValueError("V4.1 HC collapse requires the last FFN pre-mix [rows,hc]")
        node = self.node(OperatorType.VECTOR, {"elements": rows * streams * hidden, "hidden": hidden,
            "hc_mult": streams, "dtype_bytes": 2}, "bf16", "mhc_post", {
                "source_component": "vllm_0_30_v41_hc_collapse"})
        return self.trace.call(node, (expanded, pre_mix), shape=(rows, hidden), dtype="bf16")


def _mhc_prenorm_source(hardware, enabled, *, forced=False):
    """The pinned CUDA build exports tf32_hc_prenorm_gemm independently of the env flag."""
    if not (enabled or forced):
        return {}
    if not hardware.supports_source_contract("sm90_tf32_hc_prenorm_gemm_impl"):
        raise NotImplementedError("mHC needs the bundled vLLM 0.30 SM90 TF32 prenorm symbol")
    return {"source_has_deep_gemm": True, "source_deepgemm_prenorm_available": True,
            "source_deepgemm_snapshot": "vllm_0_30_cmake_pin",
            "source_split_device0_sms": int(hardware.num_compute_units)}


class SymbolicV41DelayedMHC(SymbolicOperator):
    """SM90 mhc_pre_delayed_tilelang and mhc_fused_post_pre_delayed_tilelang."""
    def __init__(self, trace, name, pool_name, model, hardware, *, variant, source_use_deep_gemm,
            workspace_scope="source_launch"):
        super().__init__(trace, name, pool_name)
        logical = workspace_scope == "logical_math_only"
        if (variant not in ("mhc_pre", "mhc_post_pre")
                or logical and (hardware is not None or source_use_deep_gemm is not None)
                or not logical and (workspace_scope != "source_launch" or hardware is None
                    or not hardware.supports_source_contract("vllm_0_30_symbolic_mhc")
                    or type(source_use_deep_gemm) is not bool)):
            raise NotImplementedError("delayed mHC requires a declared SM90 TileLang source branch")
        self.model, self.hardware = model, hardware
        self.variant, self.use_deep_gemm = variant, source_use_deep_gemm
        self.logical = logical
        self.broadcast_weight = None
        self.broadcast_controls = ()

    def __call__(self, x, pre_mix, residual=None, post_mix=None, res_mix=None):
        h, c, rows = self.model.hidden_size, self.model.hc_mult, x.shape[0]
        first = pre_mix is None
        if first != (self.variant == "mhc_pre" and x.shape == (rows, h)):
            raise ValueError("V4.1 delayed mHC identity is restricted to the initial embedding")
        if pre_mix is not None and (pre_mix.shape != (rows, c) or pre_mix.dtype != "fp32"
                or not pre_mix.is_contiguous):
            raise ValueError("V4.1 delayed mHC requires contiguous carried FP32 coefficients")
        source = (x,)
        if self.variant == "mhc_pre":
            if any(value is not None for value in (residual, post_mix, res_mix)):
                raise ValueError("V4.1 delayed pre requires its already post-mapped stream")
            residual = x
            if first:
                residual = self.trace.tensor(self.trace.unique_name(self.name + ":expanded"), (rows, c, h), "bf16")
                SymbolicCopy(self.trace, self.name + ":broadcast-copy", self.pool_name)(
                    x.unsqueeze(1).expand(rows, c, h), residual, torch213_copy=True, controls=self.broadcast_controls)
                if (self.broadcast_weight is None or self.broadcast_weight.shape != (c*(c+2), h)
                        or self.broadcast_weight.dtype != "fp32"):
                    raise ValueError("initial delayed mHC projection requires the prepared narrow FP32 weight")
                source = (x, residual, self.broadcast_weight)
        else:
            if (residual is None or post_mix is None or res_mix is None or x.shape != (rows, h)
                    or post_mix.shape != (rows, c, 1) or res_mix.shape != (rows, c, c)
                    or post_mix.dtype != "fp32" or res_mix.dtype != "fp32"):
                raise ValueError("V4.1 shifted post/pre requires the actual post-mix, combination and BF16 sublayer")
            source = (x, residual, post_mix, res_mix)
        if x.dtype != "bf16" or residual.dtype != "bf16" or residual.shape != (rows,c,h) or not residual.is_contiguous:
            raise ValueError("V4.1 mHC requires contiguous BF16 residual streams")
        inputs = source if first else (*source, pre_mix)
        shape = {"elements": rows*c*h, "hidden": h, "hc_mult": c, "dtype_bytes": 2}
        attrs = {"source_component": "vllm_0_30_symbolic_mhc", "sinkhorn_iters": self.model.hc_sinkhorn_iters,
            "source_use_deep_gemm": self.use_deep_gemm, "source_mhc_broadcast": first,
            "delayed_pre_mix": "embedding_identity" if first else "carried",
            **_mhc_prenorm_source(self.hardware, self.use_deep_gemm)}
        node = self.node(OperatorType.VECTOR, shape, "bf16", self.variant, attrs)
        outputs = (("post_mix",(rows,c,1),"fp32"), ("res_mix",(rows,c,c),"fp32"),
            ("layer_input",(rows,h),"bf16"), ("next_pre_mix",(rows,c),"fp32"))
        if self.variant == "mhc_post_pre":
            outputs = (("residual",(rows,c,h),"bf16"), *outputs)
        if self.logical:
            node = node.with_attributes({**node.attributes,
                "mathematical_program": "vllm_mhc_wrapper_math_v1",
                "symbolic_workspace_complete": False, "source_scratch_shape_bound": False})
            result = self.trace.call_outputs(node, inputs, outputs=outputs)
        else:
            splits = mhc_workspace_splits(KernelRequest(KernelType.VECTOR, self.variant,
                {"element_count": rows*c*h, "hidden": h, "hc_mult": c, "dtype_bytes": 2},
                "bf16", deployment=attrs), self.hardware)
            result = self.trace.call_outputs(node, inputs, outputs=outputs, workspace=(
                ("prenorm_mixes",(splits,rows,c*(c+2)),"fp32"), ("prenorm_sqrsum",(splits,rows),"fp32")))
        return (residual, *result) if self.variant == "mhc_pre" else result


class SymbolicMHC(SymbolicOperator):
    """vLLM 0.30 TileLang mHC wrappers, including source-owned FP32 scratch.

    Reuses the existing source split derivation. The selected DeepGEMM branch
    declares the pinned vLLM source capability and device SM count; library
    workspace, asynchronous retirement and compilation remain unbound.
    Model/decoder forwards retain and pass the four outputs normally.
    """

    def __init__(self, trace, name, pool_name, model, hardware, *, variant, source_use_deep_gemm,
            workspace_scope="source_launch"):
        super().__init__(trace, name, pool_name)
        if (model.model_type not in ("deepseek_v4", "deepseek_v41") or model.compute_dtype != "bf16"
                or variant not in ("mhc_pre", "mhc_post_pre", "mhc_post", "hc_head")):
            raise NotImplementedError("symbolic mHC requires the BF16 V4 TileLang source wrappers")
        if workspace_scope not in ("source_launch", "logical_math_only"):
            raise ValueError("mHC requires a declared source or mathematical workspace scope")
        if workspace_scope == "logical_math_only":
            if hardware is not None or source_use_deep_gemm is not None:
                raise ValueError("mathematical mHC cannot claim a native hardware/backend binding")
        elif type(source_use_deep_gemm) is not bool:
            raise TypeError("symbolic mHC requires an explicit source DeepGEMM branch")
        self.workspace_scope = workspace_scope
        self.model, self.hardware = model, hardware
        self.variant, self.source_use_deep_gemm = variant, source_use_deep_gemm

    def __call__(self, x, residual=None, post_mix=None, res_mix=None):
        h, c = self.model.hidden_size, self.model.hc_mult
        rows = x.shape[0]
        self.trace._check_tensor(x)
        if x.dtype != "bf16" or not x.is_contiguous:
            raise ValueError("mHC source requires contiguous BF16 input")
        state = (residual, post_mix, res_mix)
        if self.variant in ("mhc_pre", "hc_head"):
            if any(tensor is not None for tensor in state):
                raise ValueError("broadcast/head mHC does not consume previous sublayer state")
            expected = ((rows, h) if len(x.shape) == 2 else (rows, c, h)
                if self.variant == "mhc_pre" else (rows, c, h))
            inputs = (x,)
        else:
            if any(tensor is None for tensor in state):
                raise ValueError("mHC post/pre requires residual and both FP32 mix tensors")
            for tensor, shape, dtype in zip(state,
                    ((rows, c, h), (rows, c, 1), (rows, c, c)), ("bf16", "fp32", "fp32"), strict=True):
                self.trace._check_tensor(tensor)
                if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous:
                    raise ValueError("mHC carried state disagrees with source shape/dtype")
            expected, inputs = (rows, h), (x, *state)
        if x.shape != expected:
            raise ValueError("mHC source input shape disagrees with wrapper")
        shape = {"elements": rows * c * h, "hidden": h, "hc_mult": c,
            "dtype_bytes": x.view.element_bytes}
        attributes = {"source_component": "vllm_0_30_symbolic_mhc",
            "sinkhorn_iters": self.model.hc_sinkhorn_iters,
            "source_use_deep_gemm": self.source_use_deep_gemm,
            **({"source_mhc_broadcast": len(x.shape) == 2} if self.variant == "mhc_pre" else {}),
            **_mhc_prenorm_source(self.hardware, self.source_use_deep_gemm,
                forced=self.workspace_scope == "source_launch" and self.variant == "mhc_pre" and len(x.shape) == 2),
            **({"mathematical_program": "v41_mhc_stage_v1"}
                if self.model.model_type == "deepseek_v41" and self.variant == "mhc_post" else {})}
        node = self.node(OperatorType.VECTOR, shape, x.dtype, self.variant, attributes)
        outputs = (("residual", (rows, c, h), "bf16"),
            ("post_mix", (rows, c, 1), "fp32"), ("res_mix", (rows, c, c), "fp32"),
            ("layer_input", (rows, h), "bf16"))
        if self.variant in ("mhc_post", "hc_head"):
            output_shape = (rows, c, h) if self.variant == "mhc_post" else (rows, h)
            return self.trace.call(node, inputs, shape=output_shape, dtype=x.dtype)
        if self.workspace_scope == "logical_math_only":
            node = node.with_attributes({**node.attributes,
                "mathematical_program": "vllm_mhc_wrapper_math_v1",
                "symbolic_workspace_complete": False, "source_scratch_shape_bound": False})
            return self.trace.call_outputs(node, inputs, outputs=outputs)
        # mhc_pre_tilelang receives the previous stage's expanded tensor
        # directly. Only the initial broadcast materializes a new residual.
        expanded = self.variant == "mhc_pre" and len(x.shape) == 3
        if expanded:
            outputs = outputs[1:]
        # tilelang.py creates these wrapper outputs before calling prenorm.
        # Fused post/prenorm returns the same scratch layout as the unfused
        # source helper. The existing selector owns their exact split count.
        splits = mhc_workspace_splits(KernelRequest(KernelType.VECTOR, self.variant,
            {"element_count": rows * c * h, "hidden": h, "hc_mult": c, "dtype_bytes": x.view.element_bytes},
            x.dtype, deployment=attributes), self.hardware)
        result = self.trace.call_outputs(node, inputs, outputs=outputs, workspace=(
            ("prenorm_mixes", (splits, rows, c * (c + 2)), "fp32"),
            ("prenorm_sqrsum", (splits, rows), "fp32")))
        return (x, *result) if expanded else result


class SymbolicMHCPipelineInput:
    """V4 stage-entry mHC with the declared DeepGEMM or optional TileLang source.

    The expanded input itself is the residual; only mixes and layer input are
    fresh. The explicit env-disabled TileLang source uses one partial. GPU
    provider selection remains unbound, as for the existing prenorm stages.
    """

    def __init__(self, trace, name, pool, model, *, source_use_deep_gemm, source_context="pipeline", hardware=None):
        if source_context not in ("pipeline", "dspark", "mtp") or source_context == "dspark" and not model.is_dspark_draft:
            raise ValueError("nonbroadcast mHC requires its actual pipeline or DSpark source context")
        self.source_context = source_context
        if model.model_type not in ("deepseek_v4", "deepseek_v41") or type(source_use_deep_gemm) is not bool:
            raise NotImplementedError("V4 PP entry requires its declared DeepGEMM or optional TileLang prenorm branch")
        self.trace, self.model, self.source_use_deep_gemm = trace, model, source_use_deep_gemm
        self.impl = None
        if source_use_deep_gemm:
            if hardware is None:
                raise ValueError("V4 PP DeepGEMM prenorm requires its actual deployment HWSpec")
            self.impl = SymbolicMHC(trace, name, pool, model, hardware,
                variant="mhc_pre", source_use_deep_gemm=True)
        self.prenorm = None if source_use_deep_gemm else SymbolicOperator(trace, name + ":prenorm", pool)
        self.normalize = None if source_use_deep_gemm else SymbolicOperator(trace, name + ":normalize", pool)

    def __call__(self, x):
        if self.impl is not None:
            return self.impl(x)
        self.trace._check_tensor(x)
        rows, c, h = x.shape[0], self.model.hc_mult, self.model.hidden_size
        if x.shape != (rows, c, h) or x.dtype != "bf16" or not x.is_contiguous:
            raise ValueError("V4 PP prenorm requires its contiguous expanded BF16 hidden tensor")
        shape = {"elements": rows * c * h, "hidden": h, "hc_mult": c, "dtype_bytes": 2, "n_splits": 1}
        attrs = {"source_component": "vllm_0_30_symbolic_v4_" + self.source_context + "_prenorm",
            "source_use_deep_gemm": False, "source_mhc_broadcast": False,
            "sinkhorn_iters": self.model.hc_sinkhorn_iters}
        projection = self.prenorm.node(OperatorType.VECTOR, shape, "bf16", "mhc_prenorm", attrs)
        mixes, squared = self.trace.call_outputs(projection, (x,), outputs=(
            ("prenorm_mixes", (1, rows, c * (c + 2)), "fp32"),
            ("prenorm_sqrsum", (1, rows), "fp32")))
        normalize = self.normalize.node(OperatorType.VECTOR,
            {**shape, "sinkhorn_iters": self.model.hc_sinkhorn_iters}, "bf16", "mhc_pre_norm", attrs)
        post_mix, res_mix, layer_input = self.trace.call_outputs(normalize, (x, mixes, squared), outputs=(
            ("post_mix", (rows, c, 1), "fp32"), ("res_mix", (rows, c, c), "fp32"),
            ("layer_input", (rows, h), "bf16")))
        return x, post_mix, res_mix, layer_input


class SymbolicGather(SymbolicOperator):
    @staticmethod
    def bind_pack_views(trace, node):
        attrs = node.attributes
        if (node.kind is not OperatorType.GATHER or "source_operation" not in attrs
                or attrs["source_operation"] != "contiguous_row_slice"):
            return
        src_id, = attrs["symbolic_tensor_inputs"]
        dst_id, = attrs["symbolic_tensor_outputs"]
        src, dst = trace._views[src_id], trace._views[dst_id]
        if (src.shape != dst.shape or src.dtype != node.dtype or dst.dtype != node.dtype
                or src.allocation_id == dst.allocation_id):
            raise ValueError(f"{node.node_id}: context pack requires matching views in distinct buffers")
        views = (src.shape, src.strides_bytes, dst.strides_bytes, src.offset_bytes, dst.offset_bytes)
        if "torch213_copy_views" in attrs:
            if attrs["torch213_copy_views"] != views:
                raise ValueError(f"{node.node_id}: context pack source views changed")
            return
        trace._nodes[node.node_id] = node.with_attributes({**attrs, "torch213_copy_views": views})

    def __call__(self, x, rows, *, indices=None, source_operation=None, indices_tensor=None, contiguous_slice=False, single_cat_operand=False, controls=()):
        if source_operation is not None and (source_operation != "cat_last_dim" or indices is not None):
            raise ValueError("source cat materialization requires an unindexed copy")
        restore_port = (self.trace._sequence_ports is not None and indices == _SourceAxis("restore")
            and rows == self.trace._sequence_ports.rows and rows == x.shape[0])
        if indices is not None and not restore_port and (
                len(indices) != rows or any(type(i) is not int or not 0 <= i < x.shape[0] for i in indices)):
            raise ValueError("symbolic gather row indices are invalid")
        if indices_tensor is not None:
            self.trace._check_tensor(indices_tensor)
            if indices is None or indices_tensor.shape != (rows,) or indices_tensor.dtype != "int64":
                raise ValueError("symbolic gather requires an actual INT64 index port and its declared row projection")
        shape = x.shape if indices is None else (rows, *x.shape[1:])
        width = prod(shape[1:])
        layout = {}
        if contiguous_slice and len(x.shape) in (2, 3):
            strides = x.view.strides_bytes
            # The view offset is allocation-relative. A preceding row slice
            # can move the start by multiple full strides (e.g. mixed PCP).
            # Keep the full offset on the view, and describe the slice
            # within its first source row for the materialization contract.
            item = x.view.element_bytes
            if (strides[-1] == item and strides[0] > width * item
                    and (len(x.shape) == 2 or x.shape[1] == 1 or strides[1] == item * x.shape[-1])):
                layout = {"source_operation": "contiguous_row_slice", "source_row_stride_bytes": strides[0],
                          "source_slice_offset_bytes": x.view.offset_bytes % strides[0]}
            elif len(x.shape) == 3 and strides[-1] == item and strides[1] > item * x.shape[-1]:
                layout = {"source_operation": "contiguous_head_slice", "source_head_count": x.shape[1],
                          "source_head_stride_bytes": strides[1], "source_row_stride_bytes": strides[0],
                          "source_slice_offset_bytes": x.view.offset_bytes % strides[0]}
        node = self.node(OperatorType.GATHER,
            {"elements": prod(shape), "rows": rows, "hidden": width}, x.dtype, "gather",
            {"gather_factor": 1, "index_count": 0 if indices is None else rows,
             "index_bytes": 8, "scattered": indices is not None, "materialized_output": True,
             **({"source_operation": source_operation} if source_operation is not None else {}),
             **({"symbolic_row_indices": indices, "symbolic_source_rows": x.shape[0]}
                if indices is not None else {}),
             **({"source_single_cat_operand": x.is_contiguous} if single_cat_operand else {}), **layout})
        return self.trace.call(node, (x,) if indices_tensor is None else (x, indices_tensor),
            shape=shape, dtype=x.dtype, controls=controls)


class SymbolicRMSNorm(SymbolicOperator):
    """Source RMSNorm with an explicit CUDA or Ascend storage program.

    New CUDA wrappers accept unit-final-stride rows; the vLLM0.11 Python
    wrapper first materializes every noncontiguous input. Output allocation
    precedes either copy. Fused residual updates are in-place.
    """
    def __init__(self, trace, name, pool_name, width, epsilon, *, storage_program="vllm_c_cuda",
                 model_execution_version=None, source_batch_invariant=None):
        super().__init__(trace, name, pool_name)
        if epsilon is None or epsilon <= 0:
            raise ValueError("symbolic RMSNorm requires checkpoint epsilon")
        if storage_program not in ("vllm_c_cuda", "vllm_c_cuda_0_11", "vllm_ascend_cann",
                "vllm_0_30_v4_mtp_shared_head_triton"):
            raise ValueError("symbolic RMSNorm requires a supported source storage program")
        self.width, self.epsilon = width, epsilon
        self.storage_program = storage_program
        if model_execution_version is not None:
            if model_execution_version not in ("vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_27_1", "vllm_0_30_0"):
                raise ValueError("symbolic RMSNorm requires its declared model source version")
            if storage_program == "vllm_c_cuda_0_11" and model_execution_version != "vllm_0_11_0":
                raise ValueError("symbolic RMSNorm source version disagrees with its storage program")
        if source_batch_invariant is not None and type(source_batch_invariant) is not bool:
            raise TypeError("symbolic RMSNorm batch-invariant declaration must be boolean")
        self.model_execution_version = model_execution_version
        self.source_batch_invariant = source_batch_invariant
        self.materialize = SymbolicGather(trace, name + ":input-contiguous", pool_name)

    def __call__(self, x, residual=None):
        self.trace._check_tensor(x)
        if len(x.shape) not in (2, 3, 4):
            raise NotImplementedError("symbolic RMSNorm source supports rank2/3/4 inputs")
        if x.shape[-1] != self.width:
            raise ValueError("symbolic RMSNorm normalized width disagrees with input")
        node = self.node(OperatorType.NORM, {"rows": prod(x.shape[:-1]), "hidden": self.width},
            x.dtype, "rmsnorm" if residual is None else "add_rmsnorm", {"epsilon": self.epsilon,
                "source_storage_profile": "vllm_0_30_vllm_c_cuda" if (self.storage_program == "vllm_c_cuda"
                    and self.model_execution_version in (None, "vllm_0_30_0"))
                    else self.storage_program,
                **({"model_execution_version": self.model_execution_version}
                    if self.model_execution_version is not None else {}),
                **({"source_batch_invariant": self.source_batch_invariant}
                    if self.source_batch_invariant is not None else {})})
        if residual is not None:
            self.trace._check_tensor(residual)
            if residual.shape != x.shape or residual.dtype != x.dtype:
                raise ValueError("fused RMSNorm residual shape/dtype must match input")
        weight = self.trace.parameter_view(self.name + ":weight", (self.width,), x.dtype)
        if self.storage_program == "vllm_0_30_v4_mtp_shared_head_triton":
            if (self.model_execution_version != "vllm_0_30_0" or residual is not None
                    or len(x.shape) != 2 or not x.is_contiguous or x.dtype != "bf16"):
                raise ValueError("V4 MTP shared head requires contiguous rank-two BF16 hidden states")
            node = node.with_attributes({**node.attributes, "source_input_layout": "contiguous"})
            return self.trace.call(node, (x,), shape=x.shape, dtype=x.dtype, parameters=(weight,))
        if self.storage_program == "vllm_ascend_cann":
            # AscendRMSNorm.forward_oot returns fresh npu_{add_,}rms_norm
            # outputs. CANN additionally writes one FP32 rstd per row. Keep
            # that returned local alive until this helper returns, including
            # the discarded `_` of the residual branch. aclnn materializes
            # non-dense inputs; these buffers belong to the source call.
            contiguous = self.materialize(x, x.shape[0], contiguous_slice=True) if not x.is_contiguous else x
            inputs = (contiguous,)
            outputs = (("normalized", x.shape, x.dtype), ("rstd", (*x.shape[:-1], 1), "fp32"))
            if residual is not None:
                dense_residual = self.materialize(residual, residual.shape[0], contiguous_slice=True) if not residual.is_contiguous else residual
                inputs = (contiguous, dense_residual)
                outputs += (("residual", residual.shape, residual.dtype),)
            results = self.trace.call_outputs(node, inputs, outputs=outputs, parameters=(weight,))
            return results[0] if residual is None else (results[0], results[2])
        if residual is not None:
            # The symbolic view proves strides, not allocator alignment or
            # the runtime's batch-invariant branch. Keep those facts explicit.
            if x.is_contiguous and residual.is_contiguous:
                node = node.with_attributes({**node.attributes, "source_input_layout": "contiguous"})
            self.trace.call(node, (x, residual), shape=x.shape, dtype=x.dtype, out=x, writes=(residual,), parameters=(weight,))
            return x, residual
        # kernels/vllm_c.py's flatten/reshape branch is ROCm-only. CUDA's
        # csrc/libtorch_stable/layernorm_kernels.cu supports strided leading
        # axes directly, including the grouped views of packed QKV output.
        # Only a non-unit final stride triggers its internal contiguous copy.
        output = self.trace.tensor(node.node_id, x.shape, x.dtype)
        if self.storage_program == "vllm_c_cuda_0_11" and not x.is_contiguous:
            # vLLM0.11 _custom_ops.rms_norm calls input.contiguous() before
            # the C++ op, unlike the newer unit-final-stride CUDA wrapper.
            if (len(x.shape) not in (2, 3) or x.view.strides_bytes[-1] != x.view.element_bytes
                    or (len(x.shape) == 3 and x.view.strides_bytes[-2] != self.width * x.view.element_bytes)):
                raise NotImplementedError("vLLM0.11 RMSNorm copy requires its grouped row-strided input ABI")
            groups, rows = x.shape[0], 1 if len(x.shape) == 2 else x.shape[1]
            copy = self.materialize.node(OperatorType.ELEMENTWISE,
                {"elements": prod(x.shape)}, x.dtype, "elementwise",
                {"reads": 1, "writes": 1, "operation": "copy",
                 "model_execution_version": "vllm_0_11_0",
                 "input_materialization": "grouped_strided_to_contiguous",
                 "input_outer_groups": groups, "input_rows_per_group": rows,
                 "input_group_stride_elements": x.view.strides_bytes[0] // x.view.element_bytes,
                 "input_row_stride_elements": self.width})
            contiguous = self.trace.call(copy, (x,), shape=x.shape, dtype=x.dtype)
        else:
            contiguous = self.materialize(x, x.shape[0]) if x.view.strides_bytes[-1] != x.view.element_bytes else x
        attributes = {**node.attributes, "source_input_layout": (
            "contiguous" if self.storage_program == "vllm_c_cuda_0_11" else "unit_final_stride")}
        if (self.storage_program == "vllm_c_cuda" and self.model_execution_version == "vllm_0_30_0"
                and x.dtype == "bf16"):
            # RMSNorm passes the one-dimensional gamma parameter and preserves
            # the rank of the tensor passed to the native CUDA wrapper.
            attributes["source_weighted_norm_input_rank"] = len(contiguous.shape)
        node = node.with_attributes(attributes)
        return self.trace.call(node, (contiguous,), shape=x.shape, dtype=x.dtype, out=output, parameters=(weight,))


class SymbolicAllReduceRMSNorm:
    """vLLM model wrapper with its declared MNNVL workspace or explicit reduction."""

    def __init__(self, norm, group, config, *, name, pool_name, moe_invocation_id=None):
        if (not isinstance(norm, SymbolicRMSNorm) or not isinstance(group, ForwardCollectiveGroup)
                or not isinstance(config, (CollectiveConfig, SourceCollective)) or config.operation != "all_reduce"
                or not any(norm.trace is trace for trace in group.traces)):
            raise ValueError("source all-reduce/norm requires this rank's norm and canonical all-reduce group")
        self.norm, self.group, self.config, self.name, self.pool_name = norm, group, config, name, pool_name
        self.moe_invocation_id = moe_invocation_id

    def __call__(self, hidden_states, residual):
        if (self.group.mnnvl_fused_allreduce and hidden_states.dtype == "bf16"
                and len(hidden_states.shape) == 2 and hidden_states.shape[1] == 6144
                and hidden_states.is_contiguous and residual is not None
                and residual.is_contiguous
                and vllm_mnnvl_fused_allreduce_rmsnorm_payload_supported(
                    len(self.group.traces), prod(hidden_states.shape) * hidden_states.view.element_bytes)):
            weight = self.norm.trace.parameter_view(self.norm.name + ":weight",
                (self.norm.width,), hidden_states.dtype)
            return self.group.call(self.name, hidden_states, pool_name=self.pool_name,
                config=self.config, inplace=False, moe_invocation_id=self.moe_invocation_id,
                implementation=VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM, residual=residual,
                rmsnorm_weight=weight, rmsnorm_epsilon=self.norm.epsilon)
        reduced = self.group.call(self.name, hidden_states,
            pool_name=self.pool_name, config=self.config, inplace=False,
            moe_invocation_id=self.moe_invocation_id)
        return self.norm(reduced, residual)


@dataclass(frozen=True, slots=True)
class _MaskedEmbeddingShard:
    """Rank-local index selection. Only the vocabulary slice is static."""
    start: int
    rows: int

    def indices(self, token_ids):
        stop = self.start + self.rows
        return tuple(token - self.start if self.start <= token < stop else 0 for token in token_ids)


class SymbolicEmbedding(SymbolicOperator):
    def __init__(self, trace, name, pool_name, width, dtype, *, model_execution_version="vllm_0_30_0",
                 model_input_order=None, vocab_size=None, source_rows=None, copy_dispatch=None,
                 maca_copy_runtime_source=None):
        super().__init__(trace, name, pool_name)
        self.width, self.dtype = width, dtype
        self.bind_weight = False
        if model_execution_version not in ("vllm_0_30_0", "vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_27_1"):
            raise ValueError("symbolic embedding requires its declared source version")
        self.source = {"vllm_0_11_0": "vllm_0_11", "vllm_0_18_0": "vllm_0_18", "vllm_0_24_0": "vllm_0_24",
            "vllm_0_27_1": "vllm_0_27_1", "vllm_0_30_0": "vllm_0_30"}[model_execution_version]
        self.model_input_order = model_input_order
        if vocab_size is not None and (type(vocab_size) is not int or vocab_size <= 0):
            raise ValueError("embedding vocabulary size must be a positive integer")
        if source_rows is not None and (type(source_rows) is not int or source_rows <= 0
                or vocab_size is not None or self.source not in ("vllm_0_11", "vllm_0_18", "vllm_0_24", "vllm_0_27_1", "vllm_0_30")):
            raise ValueError("explicit embedding table rows require a supported source version and a positive shard extent")
        self.vocab_size = vocab_size
        # A TP shard is divided AFTER global padding. Re-padding a local
        # shard (e.g.192/2=96) would invent table rows and change addressing.
        self.source_rows = (source_rows if source_rows is not None else
            -(-vocab_size // 64) * 64 if vocab_size is not None else None)
        self.sharded_table = source_rows is not None
        if copy_dispatch is not None and (self.source != "vllm_0_24" or self.sharded_table):
            raise ValueError("embedding Copy dispatch requires ordinary0.24 INT32 source IDs")
        self.copy_dispatch = copy_dispatch
        if maca_copy_runtime_source is not None:
            from .runtime_inputs import MACA_COPY_RUNTIME_SOURCE
            if maca_copy_runtime_source != MACA_COPY_RUNTIME_SOURCE:
                raise ValueError("unknown MACA native Copy runtime source")
        if maca_copy_runtime_source is not None and (
                self.source != "vllm_0_24" or self.sharded_table or copy_dispatch is not None):
            raise ValueError("MACA runtime Copy requires an ordinary0.24 embedding without separate dispatch facts")
        self.maca_copy_runtime_source = maca_copy_runtime_source

    def __call__(self, ids, *, torch213_table=False, token_ids=None):
        rows = prod(ids.shape)
        input_dtype = ids.dtype
        if torch213_table and (self.source not in ("vllm_0_27_1", "vllm_0_30") or self.vocab_size is None
                or self.sharded_table or self.dtype not in ("bf16", "fp16")
                or len(ids.shape) != 1 or not ids.is_contiguous):
            raise ValueError("Torch2.13 TP1 embedding requires its unquantized contiguous 16-bit table and vector of IDs")
        masked_shard = self.source == "vllm_0_27_1" and self.sharded_table
        if masked_shard and (len(ids.shape) != 1 or not ids.is_contiguous or ids.view.offset_bytes != 0
                or ids.dtype != "int64" or self.dtype != "bf16" or token_ids is None):
            raise ValueError("vLLM0.27.1 masked gather requires contiguous Long IDs on the local BF16 table")
        id_limit = self.source_rows if masked_shard else self.vocab_size
        # Startup may declare the complete input vector or its local mask.
        # Both row counts are resolved from the current step's validated IDs.
        open_ids = self.trace._sequence_ports is not None and (
            masked_shard and type(token_ids) is _MaskedEmbeddingShard and token_ids.rows == id_limit
            or torch213_table and type(token_ids) is _SourceAxis and token_ids == _SourceAxis("input_ids"))
        if token_ids is not None and not open_ids and (not (torch213_table or masked_shard)
                or type(token_ids) is _SourceAxis or len(token_ids) != rows
                or any(type(value) is not int or not 0 <= value < id_limit for value in token_ids)):
            raise ValueError("Torch embedding requires the actual in-vocabulary input IDs")
        if ids.dtype == "int32":
            if self.sharded_table:
                raise ValueError("masked shard embedding requires its already-INT64 mask output")
            dispatch = (self.copy_dispatch if self.maca_copy_runtime_source is None else
                _maca_native_copy_dispatch(ids, self.maca_copy_runtime_source))
            cast = self.node(OperatorType.VECTOR, {"rows": rows, "elements": rows}, "int32",
                "vllm_embedding_id_widen", {"source_component": self.source + "_symbolic_embedding",
                    "embedding_source": self.source + "_unquantized_tp1",
                    **({"copy_input_contiguous": True} if self.source == "vllm_0_30" and ids.is_contiguous
                        and ids.view.offset_bytes % 32 == 0 else {}),
                    **({"copy_dispatch": dispatch} if dispatch is not None else {})})
            ids = self.trace.call(cast, (ids,), shape=ids.shape, dtype="int64")
        elif ids.dtype != "int64":
            raise ValueError("ordinary vLLM embedding requires INT32/INT64 source IDs")
        elif self.copy_dispatch is not None:
            raise ValueError("embedding Copy dispatch cannot describe an INT64 alias")
        vector_ids = len(ids.shape) == 1 and ids.is_contiguous
        if self.source == "vllm_0_30" and self.sharded_table and not vector_ids:
            raise ValueError("vLLM0.30 masked embedding requires a contiguous INT64 vector")
        node = self.node(OperatorType.GATHER,
            {"elements": rows * self.width, "rows": rows, "hidden": self.width,
             **({"source_rows": self.source_rows}
                if (self.source in ("vllm_0_11", "vllm_0_24")
                    or self.sharded_table and self.source in ("vllm_0_27_1", "vllm_0_30")
                    or self.source == "vllm_0_27_1" and torch213_table
                    or self.source == "vllm_0_30" and self.dtype in ("bf16", "fp16") and len(ids.shape) == 1)
                and self.source_rows is not None else {})}, self.dtype, "embedding",
            {"gather_factor": 1, "index_count": rows, "index_bytes": ids.view.element_bytes,
             "scattered": True, "materialized_output": True,
             # The unquantized weight parameter and fresh output are
             # independent, offset-zero CUDA allocations with aligned rows.
             **({"torch213_fresh_embedding_table": True} if torch213_table else {}),
             **({"source_operation": "embedding", "source_embedding_rows": self.source_rows}
                if self.source == "vllm_0_18" and self.source_rows is not None
                and self.dtype == "bf16" and ids.is_contiguous and len(ids.shape) == 1 else {}),
             # Keep the optional full-table port open even when the scheduler
             # has no IDs or the retained capture tail is unknown.
             **({"embedding_distinct_rows": token_ids if open_ids or token_ids is None else len(set(token_ids))}
                if torch213_table or token_ids is not None else {}),
             **({"index_select_source": "vllm_0_11_embedding",
                 **({"source_contiguous_id_vector": vector_ids} if self.dtype == "fp16" else {})}
                if self.source == "vllm_0_11" and self.source_rows is not None else {}),
             **({"embedding_source": "vllm_0_24_unquantized_index_select",
                 "model_execution_version": "vllm_0_24_0",
                 "source_contiguous_id_vector": vector_ids,
                 "source_operation": "index_select_dim0"}
                if self.source == "vllm_0_24" else {}),
             **({"embedding_source": "vllm_0_30_unquantized_tp1",
                 "model_execution_version": "vllm_0_30_0", "source_operation": "embedding",
                 **({"vocab_size": self.vocab_size, "source_contiguous_id_vector": vector_ids,
                     "embedding_input_dtype": input_dtype}
                    if self.dtype == "bf16" and not torch213_table else {})}
                if self.source == "vllm_0_30" and not self.sharded_table and self.dtype in ("bf16", "fp16")
                and len(ids.shape) == 1 and self.source_rows is not None else {}),
             **({"source_component": "vllm_0_30_symbolic_masked_embedding_gather",
                 "model_execution_version": "vllm_0_30_0",
                 "embedding_source": "vllm_0_30_masked_unquantized_tp",
                 "source_input_layout": "contiguous_ids_and_row_major_weight",
                 "source_operation": "embedding"}
                if self.source == "vllm_0_30" and self.sharded_table else {}),
             **({"embedding_source": "vllm_0_27_1_unquantized_tp1",
                 "model_execution_version": "vllm_0_27_1", "source_operation": "embedding"}
                if self.source == "vllm_0_27_1" and torch213_table else {}),
             **({"source_component": "vllm_0_27_1_symbolic_masked_embedding_gather",
                 "model_execution_version": "vllm_0_27_1",
                 "embedding_source": "vllm_0_27_1_masked_index_select",
                 "embedding_allocator_model": "native_cuda_zero_offset_reference",
                 "source_input_layout": "contiguous_ids_and_row_major_weight",
                 "source_operation": "index_select_dim0"}
                if masked_shard else {}),
             **({"symbolic_model_input_order": self.model_input_order} if self.model_input_order is not None else {})})
        if self.bind_weight:
            if self.source_rows is None:
                raise ValueError("HBFrame embedding requires the source table extent")
            weight = self.trace.parameter_view(self.name + ":weight", (self.source_rows, self.width), self.dtype)
            return self.trace.call(node, (ids,), shape=(rows, self.width), dtype=self.dtype, parameters=(weight,))
        return self.trace.call(node, (ids,), shape=(rows, self.width), dtype=self.dtype)


class SymbolicVocabParallelEmbedding(SymbolicOperator):
    """Versioned unquantized TP embedding and out-of-place all-reduce.

    Explicit scheduled IDs determine CUDA fused-branch shard ownership.
    The unquantized 16-bit/no-added-vocabulary branch reads the original INT32
    IDs and writes all partial rows, including zeros on non-owner ranks.
    vLLM0.11 CUDA and non-CUDA sources preserve mask/gather/fill stages.
    The sharded mask/gather/fill program processes every input row;
    its logical argument payloads permit unknown IDs, without binding cache
    traffic, compiled instructions or value-dependent conditional stores.
    """

    def __init__(self, trace, name, pool_name, width, vocab, group, config, *, token_ids, model_input_order=None,
                 fused=True, mask_program="vllm_0_30", dtype="bf16", model_execution_version=None,
                 reduction_inplace=False, input_values_source=None):
        super().__init__(trace, name, pool_name)
        if not isinstance(group, ForwardCollectiveGroup) or not isinstance(config, (CollectiveConfig, SourceCollective)):
            raise TypeError("TP embedding requires a virtual collective group and canonical config")
        if config.operation != "all_reduce" or not any(trace is item for item in group.traces):
            raise ValueError("TP embedding requires this rank's all-reduce group")
        if (type(vocab) is not int or vocab <= 0 or (-(-vocab // 64) * 64) % len(group.traces)
                or type(width) is not int or width <= 0):
            raise ValueError("TP embedding requires positive width and evenly padded vocabulary shards")
        ascend018 = model_execution_version == "vllm_0_18_0"
        if mask_program == "vllm_ascend_no_added_vocab" and model_execution_version not in (
                None, "vllm_0_18_0", "vllm_0_30_0"):
            raise ValueError("Ascend masked embedding requires the 0.18 or 0.30 source")
        if ascend018 and (mask_program != "vllm_ascend_no_added_vocab" or dtype != "bf16" or fused):
            raise ValueError("Ascend0.18 TP embedding requires its ordinary BF16 masked source")
        if type(reduction_inplace) is not bool:
            raise TypeError("embedding reduction alias requires an explicit boolean")
        if mask_program == "vllm_0_27_1" and (
                model_execution_version != "vllm_0_27_1" or fused
                or dtype != "bf16" or len(group.traces) < 2):
            raise ValueError("vLLM0.27.1 TP embedding requires its BF16 masked source")
        self.ascend018, self.reduction_inplace = ascend018, reduction_inplace
        # The mask/gather/fill sequence touches every physical row on each
        # shard, including the unknown tail of a captured batch.
        unknown_masked_ids = (token_ids is None and fused is False and (ascend018
            or mask_program == "vllm_ascend_no_added_vocab" and model_execution_version == "vllm_0_30_0"
            or mask_program in ("vllm_0_11", "vllm_0_24", "vllm_0_30")
            and model_execution_version in (None, mask_program + "_0")))
        if input_values_source not in (None, "legacy_dummy_retained_buffer", "legacy_graph_retained_input") or (
                input_values_source is not None and (token_ids is not None or not fused or mask_program != "vllm_0_30")):
            raise ValueError("unknown fused embedding IDs require an explicit retained legacy buffer source")
        unknown_retained_ids = input_values_source is not None
        # An unresolved AsyncScheduler output leaves the shard ownership
        # unknown at every TP width. The fused source still writes all
        # partial output rows. Keep the existing per-rank read upper bound.
        unknown_scheduled_ids = (token_ids is None and fused and mask_program == "vllm_0_30"
            and model_execution_version == "vllm_0_30_0")
        declared_ids = trace._sequence_ports is not None and type(token_ids) is _SourceAxis
        if not (unknown_masked_ids or unknown_retained_ids or unknown_scheduled_ids or declared_ids) and (
                not isinstance(token_ids, tuple) or not token_ids
                or any(type(token) is not int or not 0 <= token < vocab for token in token_ids)):
            raise ValueError("TP embedding requires explicit valid scheduled INT32 token IDs")
        if dtype not in ("bf16", "fp16"):
            raise ValueError("unquantized TP embedding requires BF16 or FP16 weights")
        self.width, self.vocab, self.token_ids, self.dtype = width, vocab, token_ids, dtype
        self.shared_weight = None
        self.group, self.config = group, config
        self.model_input_order = model_input_order
        self.input_values_source = input_values_source
        if type(fused) is not bool:
            raise TypeError("TP embedding source branch must be an explicit boolean")
        self.fused = fused
        if mask_program not in ("vllm_0_11", "vllm_0_24", "vllm_0_27_1", "vllm_0_30", "vllm_ascend_no_added_vocab"):
            raise ValueError("TP embedding requires its supported source mask program")
        if mask_program in ("vllm_0_11", "vllm_0_24", "vllm_0_27_1", "vllm_ascend_no_added_vocab") and fused:
            raise ValueError("this masked embedding source cannot select the CUDA fused branch")
        self.mask_program = mask_program

    def _masked_embedding(self, ids):
        """Native mask/gather branch (including CUDA in vLLM0.11).

        The compiled mask helper promotes bool*Python-int offsets to INT64,
        so masked_input.long() aliases its already-INT64 result. This describes
        public helper outputs, not compiler temporaries or an actual provider.
        """
        rows, tp = ids.shape[0], len(self.group.traces)
        logical_rank = self.group.participants.index(self.trace.rank)
        attributes = {"source_component": ("vllm_0_18_symbolic_masked_embedding" if self.ascend018
            else "vllm_0_11_symbolic_masked_embedding" if self.mask_program == "vllm_0_11"
            else "vllm_0_24_symbolic_masked_embedding" if self.mask_program == "vllm_0_24"
            else "vllm_0_27_1_symbolic_masked_embedding" if self.mask_program == "vllm_0_27_1"
            else "vllm_0_30_symbolic_masked_embedding"),
            "vocab_size": self.vocab, "tensor_parallel_size": tp, "tensor_parallel_rank": logical_rank,
            "mask_program": self.mask_program,
            **({"model_execution_version": "vllm_0_27_1"} if self.mask_program == "vllm_0_27_1" else {})}
        mask = SymbolicOperator(self.trace, self.name + ":mask-ids", self.pool_name)
        node = mask.node(OperatorType.VECTOR, {"rows": rows, "hidden": self.width, "elements": rows},
            "int32", "vllm_masked_embedding", {**attributes, "stage": "mask_ids"})
        masked_ids, input_mask = self.trace.call_outputs(node, (ids,), outputs=(
            ("masked_ids", (rows,), "int64"), ("input_mask", (rows,), "bool")))
        # Every foreign token is mapped to local row zero before the
        # unquantized lookup. Row zero can also be an owned token.
        shard_rows = -(-self.vocab // 64) * 64 // tp
        local_ids = None
        if self.mask_program == "vllm_0_27_1":
            # Only the ordinary unquantized module owns this dense shard.
            # An external weight view would need its own offset and strides.
            if self.shared_weight is not None:
                raise NotImplementedError("vLLM0.27.1 masked embedding needs the local module's own table")
            shard = _MaskedEmbeddingShard(logical_rank * shard_rows, shard_rows)
            local_ids = shard if type(self.token_ids) is _SourceAxis else shard.indices(self.token_ids)
        # UnquantizedEmbeddingMethod receives INT64 without another copy.
        output_parallel = SymbolicEmbedding(self.trace, self.name + ":gather", self.pool_name,
            self.width, self.dtype, model_input_order=self.model_input_order,
            model_execution_version=("vllm_0_18_0" if self.ascend018
                else "vllm_0_11_0" if self.mask_program == "vllm_0_11"
                else "vllm_0_24_0" if self.mask_program == "vllm_0_24"
                else "vllm_0_27_1" if self.mask_program == "vllm_0_27_1"
                else "vllm_0_30_0"),
            source_rows=(shard_rows if self.ascend018 or self.mask_program in (
                "vllm_0_11", "vllm_0_24", "vllm_0_27_1", "vllm_0_30", "vllm_ascend_no_added_vocab") else None))(
                    masked_ids, token_ids=local_ids)
        fill = SymbolicOperator(self.trace, self.name + ":mask-output", self.pool_name)
        node = fill.node(OperatorType.VECTOR,
            {"rows": rows, "hidden": self.width, "elements": rows * self.width}, self.dtype,
            "vllm_masked_embedding", {**attributes, "stage": "mask_output"})
        return self.trace.call(node, (output_parallel, input_mask.unsqueeze(-1)),
            shape=output_parallel.shape, dtype=self.dtype, out=output_parallel)

    def __call__(self, ids):
        self.trace._check_tensor(ids)
        if len(ids.shape) != 1 or ids.dtype != "int32" or not ids.is_contiguous:
            raise NotImplementedError("TP embedding source requires contiguous one-dimensional INT32 input")
        rows = ids.shape[0]
        if self.token_ids is not None and type(self.token_ids) is not _SourceAxis and len(self.token_ids) != rows:
            raise ValueError("TP embedding token IDs must cover every source input row")
        if not self.fused:
            output_parallel = self._masked_embedding(ids)
            return self.group.call(self.name + ":all-reduce", output_parallel,
                pool_name=self.pool_name, config=self.config, inplace=self.reduction_inplace)
        node = self.node(OperatorType.GATHER,
            {"elements": rows * self.width, "rows": rows, "hidden": self.width}, self.dtype, "embedding", {
                "source_component": "vllm_0_30_symbolic_vocab_embedding",
                "embedding_source": "vllm_0_30_cuda_unquantized_tp",
                "tensor_parallel_size": len(self.group.traces), "vocab_size": self.vocab,
                "embedding_token_ids": self.token_ids, "index_bytes": 4,
                # The ordinary unquantized method creates one weight Parameter
                # with torch.empty. This declared native CUDA allocation model
                # excludes external packed/suballocated weight views.
                **({"embedding_allocator_model": "native_cuda_zero_offset_reference"}
                   if self.shared_weight is None and self.width % 32 == 0 else {}),
                **({"embedding_input_values_source": self.input_values_source,
                    "value_dependent_shard_traffic_bound": False} if self.input_values_source is not None else {}),
                "index_count": rows, "gather_factor": 1, "scattered": True,
                "materialized_output": True,
                **({"symbolic_model_input_order": self.model_input_order} if self.model_input_order is not None else {})})
        output_parallel = self.trace.call(node, (ids,), shape=(rows, self.width), dtype=self.dtype,
            parameters=() if self.shared_weight is None else (self.shared_weight,))
        # GroupCoordinator.all_reduce explicitly returns an out-of-place result
        # for TP>1. Internal communicator buffers remain a separate boundary.
        return self.group.call(self.name + ":all-reduce", output_parallel,
            pool_name=self.pool_name, config=self.config, inplace=False)


class SymbolicRotary(SymbolicOperator):
    def __init__(self, trace, name, pool_name, heads, kv_heads, head_dim, cache, *, program=ROPE_PROGRAM_FUSED,
                 operand_semantics="aten_tensor_iterator", rotary_dim=None, model_execution_version=None,
                 full_width_neox=False):
        super().__init__(trace, name, pool_name)
        self.heads, self.kv_heads, self.head_dim, self.cache = heads, kv_heads, head_dim, cache
        self.rotary_dim = head_dim if rotary_dim is None else rotary_dim
        if (type(self.rotary_dim) is not int or not 0 < self.rotary_dim <= head_dim
                or self.rotary_dim % 2):
            raise ValueError("symbolic rotary width must be positive, even and no wider than its head")
        if len(cache.shape) != 2 or cache.shape[1] != self.rotary_dim:
            raise ValueError("symbolic rotary cache width must match its active rotation width")
        if program not in (ROPE_PROGRAM_ASCEND_NPUGRAPH_EX, ROPE_PROGRAM_ASCEND_QWEN_QKV, ROPE_PROGRAM_FUSED, ROPE_PROGRAM_NATIVE_COMPOSITE, ROPE_PROGRAM_METAX_INDUCTOR):
            raise ValueError("symbolic rotary requires its declared source program")
        if operand_semantics not in ("aten_tensor_iterator", "aclnn_materialized_operands"):
            raise ValueError("symbolic rotary requires supported source operand semantics")
        self.program = program
        if model_execution_version is not None and model_execution_version not in (
                "vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_27_1", "vllm_0_30_0"):
            raise ValueError("symbolic rotary requires its declared model source version")
        self.model_execution_version = model_execution_version
        self.operand_semantics = operand_semantics
        if type(full_width_neox) is not bool or (full_width_neox and (
                program != ROPE_PROGRAM_FUSED or model_execution_version != "vllm_0_30_0"
                or operand_semantics != "aten_tensor_iterator" or self.rotary_dim != head_dim)):
            raise ValueError("full-width NeoX layout requires the declared vLLM 0.30 CUDA rotary program")
        self.full_width_neox = full_width_neox
        if program == ROPE_PROGRAM_ASCEND_NPUGRAPH_EX and (model_execution_version != "vllm_0_18_0"
                or operand_semantics != "aclnn_materialized_operands" or cache.shape != (131072, 128)
                or (heads, kv_heads, head_dim, self.rotary_dim) != (32, 8, 128, 128)):
            raise ValueError("Ascend compiled Llama rotary requires the 0.18 full-width BF16 TP1 source")
        self.materialize = SymbolicGather(trace, name + ":input-contiguous", pool_name)

    def _binary(self, left, right, operation):
        self.trace._check_tensor(left)
        self.trace._check_tensor(right)
        if (len(left.shape) != 3 or right.shape not in (left.shape, (left.shape[0], 1, left.shape[-1]))
                or left.dtype != right.dtype):
            raise ValueError("native RoPE arithmetic requires equal dtype and explicit head broadcast")
        rows, heads, width = left.shape
        if operation not in ("mul", "add", "sub"):
            raise ValueError("unknown native RoPE arithmetic")
        if self.operand_semantics == "aclnn_materialized_operands":
            left = self.materialize(left, rows, contiguous_slice=True) if not left.is_contiguous else left
            right = self.materialize(right, rows, contiguous_slice=True) if not right.is_contiguous else right
        broadcast = {}
        if self.program == ROPE_PROGRAM_ASCEND_NPUGRAPH_EX and operation == "mul":
            if (left.dtype != "bf16" or heads not in (8, 32) or width != 64
                    or right.shape != (rows, 1, width)
                    or not left.is_contiguous or not right.is_contiguous):
                raise ValueError("compiled Ascend rotary Mul requires contiguous BF16 head broadcast")
            broadcast[CANN_ROTARY_MUL_HEAD_ATTRIBUTE] = heads
        node = SymbolicOperator(self.trace, self.name + ":" + operation, self.pool_name).node(
            OperatorType.ELEMENTWISE, {"elements": prod(left.shape)}, left.dtype, "elementwise", {
                "operation": "add" if operation == "sub" else operation, "reads": 2, "writes": 1,
                "source_operation": operation, "source_component": "vllm_symbolic_native_rotary",
                "iteration_tokens": rows, "iteration_rows": heads, "iteration_inner": width,
                **broadcast,
                **({"operand_layout": "contiguous" if self.operand_semantics == "aclnn_materialized_operands"
                    else "dim0_contiguous_dim1_broadcast"} if operation == "mul" else {})})
        return self.trace.call(node, (left, right), shape=left.shape, dtype=left.dtype)

    def _apply_native(self, x, cos, sin):
        # ApplyRotaryEmb.forward_static, BF16/neox active prefix.
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
        x1, x2 = x.split((self.rotary_dim // 2, self.rotary_dim // 2))
        o1 = self._binary(self._binary(x1, cos, "mul"), self._binary(x2, sin, "mul"), "sub")
        o2 = self._binary(self._binary(x2, cos, "mul"), self._binary(x1, sin, "mul"), "add")
        return SymbolicConcat(self.trace, self.name + ":rotate-concat", self.pool_name)(o1, o2,
            native_rotary=self.operand_semantics == "aclnn_materialized_operands")

    def _concat_suffix(self, rot, parent, role):
        if self.rotary_dim != self.head_dim:
            return SymbolicConcat(self.trace, self.name + ":" + role + "-suffix-cat", self.pool_name)(
                rot, parent.narrow(-1, self.rotary_dim, self.head_dim - self.rotary_dim))
        name = self.name + ":" + role + "-empty-suffix-cat"
        elements = prod(rot.shape)
        if self.program == ROPE_PROGRAM_ASCEND_NPUGRAPH_EX and (
                elements <= CAT_SINGLE_INPUT_TENSOR_MOVE_NUMEL if type(elements) is int
                else role in self.trace._sequence_ports.rotary_moves):
            if rot.dtype != "bf16" or not rot.is_contiguous or rot.view.offset_bytes != 0:
                raise ValueError("Ascend empty-suffix Cat requires the contiguous BF16 ConcatD result")
            node = SymbolicOperator(self.trace, name, self.pool_name).node(
                OperatorType.MEMCPY, {}, None, None, {"algorithm": "aclrt_sdma_d2d", "direction": "d2d",
                    "link": "dram", "bytes": elements * rot.view.element_bytes,
                    "source_component": "vllm_0_18_ascend_llama_empty_cat", "source_operation": "cat_last_dim"})
            return self.trace.call(node, (rot,), shape=rot.shape, dtype=rot.dtype)
        return SymbolicGather(self.trace, name, self.pool_name)(rot, rot.shape[0], source_operation="cat_last_dim",
            single_cat_operand=self.operand_semantics == "aclnn_materialized_operands")

    def _forward_native(self, positions, query, key):
        # Preserve forward_static's locals across both Q and K. Its empty
        # full-width passthrough views have no payload; aten::cat still has
        # a fresh output contract, so retain the outer copies explicitly.
        for tensor in (positions, query, key, self.cache):
            self.trace._check_tensor(tensor)
        rows = positions.shape[0]
        if (positions.shape != (rows,) or positions.dtype != "int64"
                or query.shape != (rows, self.heads * self.head_dim)
                or key.shape != (rows, self.kv_heads * self.head_dim)
                or query.dtype != "bf16" or key.dtype != "bf16" or self.cache.dtype != "bf16"
                or len(self.cache.shape) != 2 or self.cache.shape[1] != self.rotary_dim):
            raise NotImplementedError("native RoPE requires BF16 Q/K/active-width cache and INT64 positions")
        gather_shape = {"elements": rows * self.rotary_dim, "rows": rows, "hidden": self.rotary_dim}
        if self.cache.is_contiguous and positions.is_contiguous:
            # This is the actual cache extent, not the number of selected
            # rows.  Together with the existing contiguous index-select
            # contract it permits a source-derived addressing-domain check.
            gather_shape["source_rows"] = self.cache.shape[0]
        node = SymbolicOperator(self.trace, self.name + ":cos-sin", self.pool_name).node(
            OperatorType.GATHER, gather_shape,
            self.cache.dtype, "gather", {"gather_factor": 1, "index_count": rows, "index_bytes": 8,
                "scattered": True, "materialized_output": True, "source_component": "vllm_symbolic_native_rotary",
                **({"source_operation": "rotary_index_select_dim0"}
                    if self.operand_semantics == "aclnn_materialized_operands" else {})})
        # npugraph_ex emits this layer's index_select immediately after its packed
        # QKV projection on the model stream. The query view carries that ordering.
        controls = (query,) if self.program == ROPE_PROGRAM_ASCEND_NPUGRAPH_EX else ()
        cos_sin = self.trace.call(node, (self.cache, positions), shape=(rows, self.rotary_dim),
            dtype=self.cache.dtype, controls=controls)
        cos, sin = cos_sin.split((self.rotary_dim // 2, self.rotary_dim // 2))
        query_shape = query.shape
        query = query.view_as_shape(rows, self.heads, self.head_dim)
        query_rot = self._apply_native(query.narrow(-1, 0, self.rotary_dim), cos, sin)
        query = self._concat_suffix(query_rot, query, "query")
        query = query.view_as_shape(query_shape)
        key_shape = key.shape
        key = key.view_as_shape(rows, self.kv_heads, self.head_dim)
        key_rot = self._apply_native(key.narrow(-1, 0, self.rotary_dim), cos, sin)
        key = self._concat_suffix(key_rot, key, "key")
        key = key.view_as_shape(key_shape)
        return query, key

    def ascend_qwen_qkv(self, packed_qkv, positions, q_norm, k_norm):
        """Trace the Ascend QKNormRopeFusionPass replacement over its packed projection."""
        rows = packed_qkv.shape[0]
        if (self.program != ROPE_PROGRAM_ASCEND_QWEN_QKV or self.model_execution_version != "vllm_0_18_0"
                or self.operand_semantics != "aclnn_materialized_operands"
                or (self.heads, self.kv_heads, self.head_dim, self.rotary_dim) != (32, 8, 128, 128)
                or (type(rows) is not _SourceAxis and not 1 <= rows <= 8192) or packed_qkv.shape != (rows, 6144) or packed_qkv.dtype != "bf16"
                or self.cache.shape != (40960, 128) or self.cache.dtype != "bf16"
                or positions.shape != (rows,) or positions.dtype != "int64"
                or not all(t.is_contiguous for t in (packed_qkv, self.cache, positions))
                or any(norm.width != 128 or norm.epsilon != 1e-6 or norm.trace is not self.trace
                       or norm.storage_program != "vllm_ascend_cann" for norm in (q_norm, k_norm))):
            raise ValueError("Ascend Qwen3 fused normalization and rotary require the bound BF16 packed QKV frame")
        weights = tuple(self.trace.parameter_view(norm.name + ":weight", (norm.width,), "bf16")
                        for norm in (q_norm, k_norm))
        node = self.node(OperatorType.VECTOR, {"seq_len": rows, "num_query_heads": self.heads,
            "num_kv_heads": self.kv_heads, "head_dim": self.head_dim, "rotary_dim": self.rotary_dim,
            "element_count": prod(packed_qkv.shape)}, "bf16", "qkv_rmsnorm_rope", {
            "source_component": self.program, "model_execution_version": self.model_execution_version,
            "bias": False, "is_neox": True, "epsilon": q_norm.epsilon})
        return self.trace.call_outputs(node, (packed_qkv, self.cache, positions), parameters=weights, outputs=(
            ("query", (rows, 4096), "bf16"), ("key", (rows, 1024), "bf16"), ("value", (rows, 1024), "bf16")))

    def metax_compiled(self, positions, packed_qkv):
        """Inductor triton_poi_fused_1 takes packed QKV and writes K then Q."""
        rows = positions.shape[0]
        if (self.program != ROPE_PROGRAM_METAX_INDUCTOR or self.model_execution_version != "vllm_0_24_0"
                or self.operand_semantics != "aten_tensor_iterator"
                or (self.heads, self.kv_heads, self.head_dim, self.rotary_dim) != (32, 8, 128, 128)
                or (type(rows) is not _SourceAxis and not 1 <= rows <= 8192)
                or positions.shape != (rows,) or positions.dtype != "int64"
                or packed_qkv.shape != (rows, 6144) or packed_qkv.dtype != "bf16"
                or self.cache.shape != (131072, 128) or self.cache.dtype != "bf16"
                or not all(t.is_contiguous for t in (positions, packed_qkv, self.cache))):
            raise ValueError("C500 Inductor rotary requires the compiled packed QKV, positions and cache layouts")
        node = self.node(OperatorType.ROTARY, {
            "elements": rows * 5120, "seq_len": rows, "num_query_heads": self.heads,
            "num_kv_heads": self.kv_heads, "head_dim": self.head_dim,
        }, "bf16", "rotary", {"source_rope_program": self.program,
            "model_execution_version": self.model_execution_version})
        key, query = self.trace.call_outputs(node, (packed_qkv, positions, self.cache),
            outputs=(("key", (rows, 1024), "bf16"), ("query", (rows, 4096), "bf16")))
        return query, key

    def __call__(self, positions, query, key):
        if self.program in (ROPE_PROGRAM_METAX_INDUCTOR, ROPE_PROGRAM_ASCEND_QWEN_QKV):
            raise ValueError("compiled rotary requires its packed QKV input")
        if self.program in (ROPE_PROGRAM_NATIVE_COMPOSITE, ROPE_PROGRAM_ASCEND_NPUGRAPH_EX):
            start = len(self.trace._nodes)
            result = self._forward_native(positions, query, key)
            # The capture hooks this module once; preserve every internal
            # operator for lowering while retaining its invocation boundary.
            for position, identifier in enumerate(tuple(self.trace._nodes)[start:]):
                node = self.trace._nodes[identifier]
                self.trace._nodes[identifier] = node.with_attributes({**node.attributes,
                    "rope_composite_position": position, "rope_composite_tokens": positions.shape[0],
                    "rope_composite_full_width": self.rotary_dim == self.head_dim})
            return result
        if self.operand_semantics == "aclnn_materialized_operands":
            # Both full-head Ascend wrappers (Triton and torch_npu) make Q/K
            # contiguous, then update those buffers in place. This storage
            # fact does not assert either provider's launch was selected.
            query = self.materialize(query, query.shape[0]) if not query.is_contiguous else query
            key = self.materialize(key, key.shape[0]) if not key.is_contiguous else key
        rows = query.shape[0]
        layout = ({"source_input_layout": "contiguous"} if query.is_contiguous and key.is_contiguous
            else {"source_input_layout": "unit_final_stride"}
                if all(tensor.view.strides_bytes[-1] == tensor.view.element_bytes for tensor in (query, key)) else {})
        if (positions.shape != (rows,) or positions.dtype != "int64"
                or not positions.is_contiguous or not self.cache.is_contiguous):
            # The CUDA scalar helper indexes these two ports densely. Q/K
            # row/head gaps do not prove the positions/cache ABI.
            layout = {}
        # The CUDA wrapper takes token strides independently, a packed head
        # width, contiguous INT64 positions, and the cache's actual last width.
        typed_rope = self.rotary_dim != self.head_dim or (
            self.full_width_neox and bool(layout) and query.dtype == key.dtype == self.cache.dtype == "bf16"
            and query.shape == (rows, self.heads * self.head_dim)
            and key.shape == (rows, self.kv_heads * self.head_dim)
            and (rows == 1 or all(tensor.view.strides_bytes[0] >= tensor.shape[1] * tensor.view.element_bytes
                for tensor in (query, key))))
        node = self.node(OperatorType.ROTARY,
            {"elements": rows * (self.heads + self.kv_heads) * self.rotary_dim,
             "seq_len": rows, "num_query_heads": self.heads, "num_kv_heads": self.kv_heads,
             "head_dim": self.head_dim, **({"rotary_dim": self.rotary_dim}
                 if typed_rope else {})}, query.dtype,
            "rope" if typed_rope else "rotary",
            {**({"key_present": True, "is_neox": True} if typed_rope else {}),
             "source_rope_program": "vllm_fused_rotary",
             **({"context_positions": self.trace.token_layout.positions}
                if self.trace.token_layout is not None and self.trace.token_layout.context is not None else {}),
             **({"model_execution_version": self.model_execution_version}
                 if self.model_execution_version is not None else {}),
             **layout})
        self.trace.call(node, (positions, query, key, self.cache), shape=query.shape,
            dtype=query.dtype, out=query, writes=(key,))
        return query, key


def gqa_cache_shape(capacity_tokens, kv_heads, head_dim):
    """Pure persistent GQA layout shared by actual constructors and binders."""
    if any(type(value) is not int or value <= 0 for value in (capacity_tokens, kv_heads, head_dim)):
        raise ValueError("GQA cache geometry requires positive integer extents")
    return (2, capacity_tokens, kv_heads, head_dim)


def fa3_gqa_model_call_facts(hardware, version, *, page_size, graph_configured_mode="NONE",
                             max_capture_tokens=0, query_tokens=None, full_decode=False):
    """vLLM 0.30 CacheConfig and FlashAttentionMetadataBuilder defaults.

    FULL configuration fixes the requested split count inside the capture
    bound, including steps whose attention runs eager. Zero requests automatic
    selection by the implementation. The shared metadata is built once.
    """
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.flash_attn_workload import (
        FA3_GQA_DEFAULT_GRAPH_SPLITS_030, FA3_GQA_PREFILL_030_SOURCE_REVISION, require_fa3_gqa_caller,
    )
    if version != "vllm_0_30_0":
        raise ValueError("FA3 GQA source facts require the explicit ordinary vLLM0.30 scenario")
    require_fa3_gqa_caller(hardware)
    if page_size is not None and (type(page_size) is not int or page_size < 16 or page_size % 16):
        raise ValueError("FA3 GQA requires the declared aligned page size")
    if graph_configured_mode not in ("NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"):
        raise ValueError("FA3 caller requires an explicit supported graph configuration")
    if type(max_capture_tokens) is not int or max_capture_tokens < 0:
        raise ValueError("FA3 caller capture bound must be a nonnegative integer")
    if graph_configured_mode == "NONE":
        if max_capture_tokens != 0 or query_tokens is not None:
            raise ValueError("an eager caller cannot discard supplied graph facts")
    elif type(query_tokens) is not int or query_tokens <= 0:
        raise ValueError("FA3 graph-configured caller requires its actual positive logical token count")

    if type(full_decode) is not bool or full_decode and (
            graph_configured_mode not in ("FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
            or query_tokens > max_capture_tokens):
        raise ValueError("FA3 FULL caller requires its exact capture configuration")
    full = graph_configured_mode in ("FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
    splits = FA3_GQA_DEFAULT_GRAPH_SPLITS_030 if full and query_tokens <= max_capture_tokens else 0
    facts = {
        "fa3_gqa_page_size": 16 if page_size is None else page_size,
        "fa3_gqa_page_origin": "vllm030_CacheConfig_default" if page_size is None else "declared_hbm_tier",
        "fa3_gqa_num_splits": splits,
        "fa3_gqa_scheduler_metadata_precomputed": True,
        "fa3_gqa_source_revision": FA3_GQA_PREFILL_030_SOURCE_REVISION,
        "fa3_gqa_caller_scenario": "vllm030_ordinary_eager_default_aot",
        "fa3_gqa_runtime_binary_bound": False,
    }
    if graph_configured_mode != "NONE":
        facts.update(fa3_gqa_caller_scenario="vllm030_graph_configured_eager_attention_default_aot",
                     fa3_gqa_graph_configured_mode=graph_configured_mode,
                     fa3_gqa_max_capture_tokens=max_capture_tokens, fa3_gqa_query_tokens=query_tokens)
    if full_decode:
        facts["fa3_gqa_caller_scenario"] = "vllm030_full_decode_zero_request_tail_default_aot"
    return facts


def gqa_full_source_metadata(q_lens, kv_lens, slot_mapping, token_shape):
    """Pure CUDA FULL attention metadata, not an operator or a model graph."""
    if token_shape.runtime_mode != "FULL" or token_shape.logical_tokens != sum(q_lens):
        raise ValueError("GQA metadata requires its declared FULL token domain")
    shape = token_shape.attention_shape(q_lens, kv_lens, uniform_decode_query_len=1)
    return {"attention_shape": shape, "kv_len": max(kv_lens),
        "kv_lens": kv_lens, "slot_mapping": (slot_mapping + (-1,) * token_shape.padding_tokens
            if token_shape.vllm_model_runner == "v2" else slot_mapping)}


class SymbolicAttention(SymbolicOperator):
    def __init__(self, trace, name, pool_name, heads, kv_heads, head_dim, cache, q_lens, kv_lens, slot_mapping,
                 *, profile_no_metadata=False, model_execution_version="vllm_0_30_0", legacy_dummy_run=False,
                 ascend_compiled_packed_value=False):
        super().__init__(trace, name, pool_name)
        if type(ascend_compiled_packed_value) is not bool or (ascend_compiled_packed_value and
                (model_execution_version, heads, kv_heads, head_dim) != ("vllm_0_18_0", 32, 8, 128)):
            raise ValueError("compiled Ascend packed V requires the 0.18 BF16 Llama GQA layout")
        self.ascend_compiled_packed_value = ascend_compiled_packed_value
        if model_execution_version not in ("vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_30_0"):
            raise ValueError("attention source requires a supported model execution version")
        self.model_execution_version = model_execution_version
        if type(profile_no_metadata) is not bool or ((cache is None) != profile_no_metadata):
            raise ValueError("attention profiling must explicitly omit the unused KV arena")
        if type(legacy_dummy_run) is not bool or legacy_dummy_run and (
                not profile_no_metadata or model_execution_version != "vllm_0_30_0"):
            raise ValueError("legacy dummy attention requires its0.30 metadata=None source")
        self.legacy_dummy_run = legacy_dummy_run
        self.heads, self.kv_heads, self.head_dim, self.cache = heads, kv_heads, head_dim, cache
        self.q_lens, self.kv_lens = q_lens, kv_lens
        self.slot_mapping = slot_mapping
        self.native_cache_geometry = None
        self.slot_tensor = None
        self.profile_no_metadata = profile_no_metadata
        self.graph_token_shape = None
        self.graph_attention_source = "cuda_graph_v1"
        self.fa3_full_aot = None
        self.context_layout = None
        self.update = SymbolicOperator(trace, name + ":kv-update", pool_name)

    @property
    def fresh_context(self):
        ports = self.trace._sequence_ports
        return self.q_lens == self.kv_lens if ports is None else ports.fresh

    def ascend_fia_return_copy(self, output):
        """AscendAttentionBackendImpl.forward assigns the returned output slice to itself."""
        ports = self.trace._sequence_ports
        rows = sum(self.q_lens) if ports is None else ports.rows
        if (self.model_execution_version != "vllm_0_18_0" or self.graph_token_shape is not None
                or self.profile_no_metadata or not self.fresh_context or output.dtype != "bf16"
                or output.shape != (rows, self.heads * self.head_dim) or not output.is_contiguous):
            raise ValueError("Ascend FIA return copy requires the fresh uncaptured prefill output")
        # reshape_and_cache returns the supplied allocation and forward_impl
        # writes FIA's fresh result into it. The two full-prefix slices in
        # forward alias that allocation. The operator launches a TensorMove.
        parent = output.view_as_shape(rows, self.heads, self.head_dim)
        source = parent.narrow(0, 0, rows)
        destination = parent.narrow(0, 0, rows)
        copy = SymbolicOperator(self.trace, self.name + ":output-return-copy", self.pool_name)
        node = copy.node(OperatorType.ELEMENTWISE, {"elements": prod(destination.shape)}, output.dtype, "elementwise", {
            "operation": "copy", "reads": 1, "writes": 1, "source_component": "symbolic_ascend_fia_output_copy"})
        self.trace.call(node, (source,), shape=destination.shape, dtype=output.dtype, out=destination)

    def _materialize_packed_value(self, value, consumer, dependency):
        # Attention.forward passes V as [rows, kv_heads, head_dim]. Each
        # consuming CANN call materializes its own noncontiguous packed slice.
        if value.is_contiguous:
            return value
        rows = value.shape[0]
        value = value.view_as_shape(rows, self.kv_heads, self.head_dim)
        head_bytes = self.head_dim * value.view.element_bytes
        row_bytes = (self.heads + 2 * self.kv_heads) * head_bytes
        if (value.dtype != "bf16" or value.view.strides_bytes != (row_bytes, head_bytes, 2)
                or value.view.offset_bytes % row_bytes != (self.heads + self.kv_heads) * head_bytes):
            raise ValueError("compiled Ascend V must be the trailing contiguous heads of packed QKV")
        return SymbolicGather(self.trace, self.name + ":" + consumer + "-value-slice", self.pool_name)(
            value, rows, contiguous_slice=True, controls=(dependency,))

    def write_cache(self, k, v, slots, *, valid_rows=None, physical_rows=None, cache_inputs=None, slot_tensor=None):
        padded_slots = valid_rows is not None
        ports = self.trace._sequence_ports
        if ports is None:
            launch_rows = len(slots)
        else:
            if slots is not ports.slots:
                raise ValueError("symbolic GQA write lost its slot mapping")
            launch_rows = physical_rows if padded_slots else ports.rows
        if physical_rows is None:
            physical_rows = launch_rows
        if (not launch_rows or k.shape[0] != v.shape[0] or prod(k.shape) != prod(v.shape) or k.dtype != v.dtype
                or (not padded_slots and k.shape[0] != launch_rows)):
            raise ValueError("GQA cache writes require matching K/V rows and slots")
        update = self.update.node(OperatorType.KV_UPDATE,
            {"elements": launch_rows * self.kv_heads * self.head_dim,
             "seq_len": launch_rows, "num_kv_heads": self.kv_heads, "head_dim": self.head_dim},
            k.dtype, "paged_kv_cache", {**PAGED_KV_CACHE_ATTRIBUTES,
                "model_execution_version": self.model_execution_version,
                **({"source_input_layout": "contiguous"} if k.is_contiguous and v.is_contiguous else
                    {"source_input_layout": "unit_final_stride"} if all(
                        tensor.view.strides_bytes[-1] == tensor.view.element_bytes
                        and (len(tensor.shape) == 2 or len(tensor.shape) == 3
                            and tensor.view.strides_bytes[-2] == self.head_dim * tensor.view.element_bytes)
                        for tensor in (k, v)) else {}),
                "symbolic_slot_mapping": slots,
                **({"slot_mapping_all_valid": False, "valid_token_count": valid_rows} if padded_slots else {}),
                "slot_mapping_scope": ("native_scheduler_page_slots" if self.native_cache_geometry is not None
                    or self.context_layout is not None and self.context_layout.layout.read_slots is not None
                    else "declared_logical_pool_not_native_physical_pages"),
                **({"symbolic_physical_token_extent": physical_rows, "graph_padding_slot": -1}
                    if self.graph_token_shape is not None else {})})
        inputs = cache_inputs if padded_slots else (k, v)
        port = self.slot_tensor if slot_tensor is None else slot_tensor
        if port is not None:
            if (port.shape != (physical_rows,) or port.dtype != "int64"
                    or ports is None and physical_rows < launch_rows):
                raise ValueError("symbolic GQA slot port requires one INT64 slot per query row")
            inputs += (port if physical_rows == launch_rows else port.narrow(0, 0, launch_rows),)
        self.trace.call(update, inputs, shape=self.cache.shape, dtype=self.cache.dtype, out=self.cache)

    def __call__(self, q, k, v):
        if self.context_layout is not None:
            return self.context_layout(self, q, k, v)
        ports = self.trace._sequence_ports
        rows = sum(self.q_lens) if ports is None else ports.rows
        physical_rows = rows
        graph_attributes = {"graph_runtime_mode": "NONE"}
        dynamic_metadata = None
        full_output = None
        source_inputs = None
        if self.graph_attention_source not in ("cuda_graph_v1", "ascend_0_18_full_fia", "ascend_0_18_piecewise_fia"):
            raise ValueError("unknown source attention graph program")
        ascend_piecewise = self.graph_attention_source == "ascend_0_18_piecewise_fia"
        if ascend_piecewise and (self.model_execution_version != "vllm_0_18_0"
                or self.graph_token_shape is not None and self.graph_token_shape.runtime_mode != "PIECEWISE"):
            raise ValueError("Ascend PIECEWISE FIA source requires explicit0.18 PIECEWISE or overflow NONE")
        if ascend_piecewise:
            graph_attributes["source_attention_program"] = "ascend_0_18_piecewise_fia"
        ascend_full = self.graph_token_shape is not None and self.graph_attention_source == "ascend_0_18_full_fia"
        if ascend_full and self.graph_token_shape.runtime_mode != "FULL":
            raise ValueError("Ascend FIA padding source requires FULL execution")
        shape = self.graph_token_shape
        padded_slots = (shape is not None and shape.vllm_model_runner == "v2"
            and (shape.padding_tokens > 0 if ports is None else shape.padded))
        valid_rows = rows
        if ports is None and shape is not None and shape.runtime_mode == "FULL" and shape.vllm_model_runner is None:
            if shape.idle_decode or len(self.slot_mapping) > rows:
                # V1 _get_slot_mappings supplies the complete DP consensus
                # width. _dummy_run masks even its one attention query.
                valid_rows = shape.kv_write_tokens
                if (self.fa3_full_aot is None or len(self.slot_mapping) != shape.model_input_tokens
                        or self.slot_mapping[valid_rows:] != (-1,) * (shape.model_input_tokens - valid_rows)):
                    raise ValueError("FULL paged KV requires the captured FA3 slot vector and masked tail")
                padded_slots = True
        if padded_slots:
            if self.model_execution_version != "vllm_0_30_0" or self.graph_attention_source != "cuda_graph_v1":
                raise ValueError("padded slot tensor requires the vLLM 0.30 GPU attention source")
            cache_inputs = (k, v)
        if self.graph_token_shape is not None:
            token_shape = self.graph_token_shape
            if ((ports is None and token_shape.worker_prepad
                    and self.model_execution_version not in ("vllm_0_11_0", "vllm_0_30_0"))
                    or token_shape.logical_tokens != rows
                    or (token_shape.runtime_mode == "FULL" and not ascend_full and ports is None
                        and any(length != 1 for length in self.q_lens))
                    or any(value.shape[0] != token_shape.model_input_tokens for value in (q, k, v))):
                raise ValueError("captured GQA requires physical padded inputs and logical single-token decode")
            physical_rows = token_shape.model_input_tokens
            # GPUModelRunner pads attention metadata only for FULL. PIECEWISE
            # keeps the custom attention/KV ops eager with active lengths,
            # while Attention.forward's output allocation follows padded Q.
            if token_shape.runtime_mode == "FULL":
                if ascend_full:
                    from .graph_padding import GraphAttentionShape
                    fresh = self.fresh_context
                    attention_shape = (GraphAttentionShape.from_ascend_full(token_shape, self.q_lens, self.kv_lens,
                        prefill_no_cache=fresh) if ports is None else ports)
                    source_inputs = (q, k, v) if fresh else (q, self.cache)
                elif ports is not None:
                    # Graph buffers are known. Only per-request lengths and
                    # slot values wait for the scheduler.
                    attention_shape = ports
                else:
                    dynamic_metadata = gqa_full_source_metadata(
                        self.q_lens, self.kv_lens, self.slot_mapping, token_shape)
                    attention_shape = dynamic_metadata["attention_shape"]
                graph_attributes = {"graph_runtime_mode": "FULL",
                    "model_input_q_lens": attention_shape.model_input_q_lens if ports is None else ports.query,
                    "model_input_kv_lens": attention_shape.model_input_kv_lens if ports is None else ports.kv}
                if self.model_execution_version == "vllm_0_30_0":
                    graph_attributes.update(graph_logical_tokens=rows, graph_model_input_tokens=physical_rows)
                if ascend_full:
                    graph_attributes.update({"mathematical_program": "ascend_0_18_full_fia_softmax_v1",
                        "ascend_fia_prefill_no_cache": fresh, "symbolic_workspace_complete": False})
            full_output = self.trace.tensor(self.trace.unique_name(self.name + ":physical-output"),
                (physical_rows, self.heads * self.head_dim), q.dtype)
            q, k, v = (value.narrow(0, 0, rows) for value in (q, k, v))
            if ports is not None and rows != physical_rows:
                # FULL FIA retains a physical Q input. Its unused logical
                # prefix is still a recorded view of that same allocation.
                self.trace._active_prefix_views.update(t.view.view_id for t in (q, k, v))
        if self.profile_no_metadata:
            if self.legacy_dummy_run:
                output = self.trace.tensor(self.trace.unique_name(self.name + ":dummy-output"),
                    (rows, self.heads * self.head_dim), q.dtype)
                first = len(self.trace._nodes)
                result = SymbolicFillZero(self.trace, self.name + ":dummy-output-zero", self.pool_name)(
                    output, controls=(q, k, v))
                if self.trace._capture is not None:
                    self.trace.mark_eager_attention(first)
                return result
            # Attention.forward allocates output; FlashAttentionImpl.forward
            # fills it when attn_metadata is None. The dummy runner's -1 slots
            # skip KV writes. This allocation trace has no timing contract.
            node = self.node(OperatorType.VECTOR, {"elements": rows * self.heads * self.head_dim},
                q.dtype, "symbolic_storage_only", {"source_operation": "flash_attention_profile_fill"})
            return self.trace.call(node, (q, k, v), shape=(rows, self.heads * self.head_dim), dtype=q.dtype)
        eager_frontend_output = None
        if ascend_piecewise:
            eager_frontend_output = (full_output.narrow(0, 0, rows) if full_output is not None else
                self.trace.tensor(self.trace.unique_name(self.name + ":frontend-output"),
                    (rows, self.heads * self.head_dim), q.dtype))
        elif (full_output is None and self.model_execution_version == "vllm_0_18_0"
                and ((any(n != 1 for n in self.q_lens) if ports is None else ports.query != 1) or self.fresh_context)):
            eager_frontend_output = self.trace.tensor(self.trace.unique_name(self.name + ":frontend-output"),
                (rows, self.heads * self.head_dim), q.dtype)
        fia_controls = ()
        if self.native_cache_geometry is not None:
            pages, page_tokens = self.native_cache_geometry
            graph_attributes["native_kv_block_size_tokens"] = page_tokens
            if ascend_full or eager_frontend_output is not None:
                # _build_attn_state selects PrefillNoCache only if all rows
                # start at zero. _get_fia_params reads pages in the other states.
                if self.fresh_context:
                    if not ascend_full:
                        source_inputs = (q, k, v)
                    fia_controls = (self.cache,)
                else:
                    query = source_inputs[0] if ascend_full else q
                    shape = (pages, page_tokens, self.kv_heads * self.head_dim)
                    source_inputs = (query, *(self.cache.narrow(0, side, 1).view_as_shape(shape)
                        for side in (0, 1)))
        # A cached FULL FIA reads the page arena. Fresh prefill consumes the
        # original V again (including graph padding), after the cache write.
        compiled_fia = self.ascend_compiled_packed_value and (ascend_full or eager_frontend_output is not None)
        direct_fia_value = None
        if compiled_fia:
            if self.fresh_context:
                source_inputs = source_inputs if ascend_full else (q, k, v)
                direct_fia_value = source_inputs[2]
                fia_controls = (self.cache,)
            v = self._materialize_packed_value(v, "kv-update", k)
        slots = self.slot_mapping if dynamic_metadata is None else dynamic_metadata["slot_mapping"]
        if padded_slots and dynamic_metadata is None and ports is None:
            slots = slots + (-1,) * self.graph_token_shape.padding_tokens
        self.write_cache(k, v, slots, valid_rows=valid_rows if padded_slots else None,
            physical_rows=physical_rows, cache_inputs=cache_inputs if padded_slots else None)
        if direct_fia_value is not None:
            source_inputs = (*source_inputs[:2], self._materialize_packed_value(direct_fia_value, "fia", self.cache))
        node = self.node(OperatorType.FLASH_ATTN,
            {"batch": (len(attention_shape.model_input_q_lens) if ascend_full and ports is None else physical_rows if self.graph_token_shape is not None
                       and self.graph_token_shape.runtime_mode == "FULL" else len(self.q_lens) if ports is None else ports.batch),
             "q_len": max(attention_shape.model_input_q_lens) if ascend_full and ports is None else max(self.q_lens) if ports is None else ports.query,
             "kv_len": (dynamic_metadata["kv_len"] if dynamic_metadata is not None else
                 max(attention_shape.model_input_kv_lens) if ascend_full and ports is None else max(self.kv_lens) if ports is None else ports.kv),
             "head_dim": self.head_dim, "num_query_heads": self.heads, "num_kv_heads": self.kv_heads},
            q.dtype, "decode" if (all(n == 1 for n in self.q_lens) if ports is None else ports.query == 1) else "prefill",
            {"causal": True, "kv_layout": "paged_varlen", "kv_dist": "uniform",
             "source_component": "symbolic_gqa_mathematical",
             "source_model_execution_version": self.model_execution_version,
             "source_output_rows": physical_rows,
             "q_lens": self.q_lens, "kv_lens": (self.kv_lens if dynamic_metadata is None else dynamic_metadata["kv_lens"]),
             "fa_ksteps": None, "fa_eff_mfrac": 1.0, "split_policy": "serving", **graph_attributes})
        if ascend_full:
            # FIA.out receives the full physical query/output. Only the
            # preceding KV producer consumes the active K/V prefix. The
            # fresh path reads direct K/V; cache paths read the persistent
            # arena. Keep source ordering without inventing a cache read.
            # full_graph_fia also supplies a fresh one-element BF16 LSE
            # placeholder to the same .out call. Its unknown library workspace
            # is a separate boundary, not a zero-byte scratch declaration.
            lse = self.trace.tensor(self.trace.unique_name(self.name + ":softmax-lse"), (1,), q.dtype)
            return self.trace.call(node, source_inputs, shape=full_output.shape, dtype=q.dtype,
                out=full_output, writes=(lse,), controls=(self.cache,) if fresh else ())
        if eager_frontend_output is not None:
            # forward_fused_infer_attention returns a fresh FIA result,
            # then assigns it into Attention.forward's owning output.
            # Allocate the destination before FIA, retaining both live
            # buffers and the source-visible copy dependency.
            output = eager_frontend_output
            result = self.trace.call(node, (q, k, v, self.cache) if source_inputs is None else source_inputs,
                shape=output.shape, dtype=q.dtype, controls=fia_controls)
            copy = SymbolicOperator(self.trace, self.name + ":output-copy", self.pool_name)
            copy_node = copy.node(OperatorType.ELEMENTWISE, {"elements": rows * self.heads * self.head_dim},
                q.dtype, "elementwise", {"operation": "copy", "reads": 1, "writes": 1,
                    "source_component": "symbolic_ascend_fia_output_copy",
                    **({"source_attention_program": "ascend_0_18_piecewise_fia"} if ascend_piecewise else {})})
            copied = self.trace.call(copy_node, (result,), shape=output.shape, dtype=q.dtype, out=output)
            return full_output if ascend_piecewise and full_output is not None else copied
        if self.fa3_full_aot is not None:
            metadata,semaphore,cu,seq,layout,prepare_id,copy_id,clear_id=self.fa3_full_aot
            operands=(q,k,v,self.cache,cu,seq,metadata)
            node=node.with_attributes({**node.attributes,"fa3_full_aot_prepare_node":prepare_id,
                "fa3_full_aot_copy_node":copy_id,"fa3_full_aot_clear_node":clear_id,
                "fa3_full_aot_layout":layout,"fa3_full_aot_group":metadata.view.allocation_id,
                "fa3_full_aot_input_producers":tuple(self.trace._writers[t.view.allocation_id] for t in operands)})
            if full_output is None:
                return self.trace.call(node,operands,shape=(rows,self.heads*self.head_dim),dtype=q.dtype,
                    writes=(semaphore,))
            self.trace.call(node,operands,shape=(rows,self.heads*self.head_dim),dtype=q.dtype,
                out=full_output.narrow(0,0,rows),writes=(semaphore,))
            return full_output
        if full_output is None:
            return self.trace.call(node, (q, k, v, self.cache), shape=(rows, self.heads * self.head_dim), dtype=q.dtype)
        self.trace.call(node, (q, k, v, self.cache), shape=(rows, self.heads * self.head_dim), dtype=q.dtype,
            out=full_output.narrow(0, 0, rows))
        return full_output


def torch213_aligned_index_rows(tensor):
    """AdvancedIndex::restride_src sets the indexed stride to zero.

    IndexKernel.cu passes the original pitch separately. Each selected
    row must be contiguous and aligned, including after a packed SP split.
    """
    if tensor.is_contiguous:
        return True
    if len(tensor.shape) != 2 or tensor.dtype != "bf16" or type(tensor.shape[1]) is not int:
        return False
    # Only the K3 target view of the four-way SP gather is bound here.
    return (tensor.view.strides_bytes == (4 * tensor.shape[1] * 2, 2)
            and tensor.view.offset_bytes == 0 and tensor.shape[1] % 16 == 0)


class SymbolicLogitsRowSelect(SymbolicOperator):
    """GPUModelRunner's materialized 16-bit indexing with INT32 caller IDs.

    The index producer is an explicit metadata input. Unknown ATen internal
    index conversion, scratch and launch are not assigned zero storage.
    """

    def __call__(self, hidden_states, indices, *, selected_indices, model_execution_version="vllm_0_30_0",
                 hardware_id="nvidia_a800", disable_index_broadcast=None):
        self.trace._check_tensor(hidden_states)
        self.trace._check_tensor(indices)
        if (len(hidden_states.shape) != 2 or hidden_states.dtype not in ("bf16", "fp16") or len(indices.shape) != 1
                or indices.dtype != "int32" or (self.trace._sequence_ports is not None
                and selected_indices is not self.trace._sequence_ports.indices)
                or self.trace._sequence_ports is None and (not isinstance(selected_indices, tuple)
                or len(selected_indices) != indices.shape[0]
                or any(type(index) is not int or not 0 <= index < hidden_states.shape[0] for index in selected_indices)
                or any(a >= b for a, b in zip(selected_indices, selected_indices[1:])))):
            raise ValueError("plain target row selection requires BF16/FP16 hidden and increasing explicit INT32 indices")
        rows, width = indices.shape[0], hidden_states.shape[1]
        if disable_index_broadcast is not None:
            if type(disable_index_broadcast) is not bool:
                raise TypeError("index broadcast flag must be boolean")
            if hardware_id != "metax_c500" or model_execution_version != "vllm_0_24_0":
                raise ValueError("index broadcast dispatch requires its C5000.24 source")
        if model_execution_version not in ("vllm_0_30_0", "vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_27_1"):
            raise ValueError("symbolic logits selection requires its declared source version")
        if hidden_states.dtype == "fp16" and model_execution_version in ("vllm_0_18_0", "vllm_0_27_1"):
            raise NotImplementedError("FP16 target selection requires the ordinary0.11 or0.30 source")
        source = {"vllm_0_11_0": "vllm_0_11", "vllm_0_18_0": "vllm_0_18", "vllm_0_24_0": "vllm_0_24",
            "vllm_0_27_1": "vllm_0_27_1", "vllm_0_30_0": "vllm_0_30"}[model_execution_version]
        index_source = "query_start_loc_int32"
        if model_execution_version in ("vllm_0_11_0", "vllm_0_24_0"):
            if not hidden_states.is_contiguous or hidden_states.view.offset_bytes % 16:
                raise NotImplementedError("bound0.11 row indexing requires contiguous aligned hidden rows")
            # TensorAdvancedIndexingUtils.h::make_info materializes Int
            # indices as Long before advanced indexing. Keep the caller's
            # INT32 input and the fresh internal allocation as distinct ports.
            cast = self.node(OperatorType.ELEMENTWISE, {"elements": rows}, "int32", "elementwise",
                {"operation": "cast_int32_int64", "reads": 1, "writes": 1,
                 "tensor_iterator_source": "aten_advanced_indexing_long",
                 "model_execution_version": model_execution_version})
            indices = self.trace.call(cast, (indices,), shape=indices.shape, dtype="int64")
            index_source = "query_start_loc_int32_to_int64"
        node = self.node(OperatorType.VECTOR, {"elements": rows * width, "rows": rows, "hidden": width,
            "source_rows": hidden_states.shape[0]}, hidden_states.dtype, "vllm_logits_row_select", {
                "source_component": source + "_symbolic_logits_boundary", "model_execution_version": model_execution_version,
                "index_source": index_source, "selected_indices": selected_indices,
                **({"torch213_index_aligned": True} if model_execution_version == "vllm_0_30_0"
                    and torch213_aligned_index_rows(hidden_states) and hidden_states.view.offset_bytes % 32 == 0
                    and indices.is_contiguous and indices.view.offset_bytes % 32 == 0 and width % 128 == 0 else {}),
                **({"disable_index_broadcast": disable_index_broadcast} if disable_index_broadcast is not None else {}),
                "symbolic_workspace_complete": False})
        return self.trace.call(node, (hidden_states, indices), shape=(rows, width), dtype=hidden_states.dtype)


class SymbolicTPLogitsProcessor(SymbolicOperator):
    """16-bit ParallelLMHead + CUDA all-gather + source reshape suffix.

    Both base and PyNccl communicator suffixes move the rank-major axis to
    the vocabulary dimension. Multi-row nontrivial shards require a fresh
    row-major materialization; one row is a view of the collective backing.
    Provider/allocator and library-internal workspace remain unbound.
    """

    def __init__(self, trace, name, pool_name, *, hidden_size, vocab_size, group, config,
                 model_execution_version="vllm_0_30_0"):
        super().__init__(trace, name, pool_name)
        if model_execution_version not in ("vllm_0_11_0", "vllm_0_18_0", "vllm_0_24_0", "vllm_0_30_0", "vllm_0_27_1"):
            raise ValueError("TP logits require their explicitly supported source version")
        if (not isinstance(group, ForwardCollectiveGroup) or not isinstance(config, (CollectiveConfig, SourceCollective))
                or config.operation != "all_gather" or not any(trace is item for item in group.traces)):
            raise ValueError("TP logits require this rank's canonical all-gather group")
        if type(hidden_size) is not int or hidden_size <= 0 or type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError("TP logits require positive checkpoint hidden/vocabulary sizes")
        padded = -(-vocab_size // 64) * 64
        if padded % len(group.traces) or padded // len(group.traces) <= 1:
            raise NotImplementedError("TP logits require evenly sharded nontrivial padded vocabulary")
        self.hidden_size, self.vocab_size, self.padded_vocab = hidden_size, vocab_size, padded
        self.group, self.config = group, config
        self.model_execution_version = model_execution_version
        self.source_component = ("vllm_0_27_1_symbolic_logits_boundary" if model_execution_version == "vllm_0_27_1"
            else "vllm_0_18_symbolic_logits_boundary" if model_execution_version == "vllm_0_18_0"
            else "vllm_0_24_symbolic_logits_boundary" if model_execution_version == "vllm_0_24_0"
            else "vllm_0_11_symbolic_logits_boundary" if model_execution_version == "vllm_0_11_0"
            else "vllm_0_30_symbolic_logits_boundary")
        self.lm_head = SymbolicLinear(trace, name + ":projection", pool_name, hidden_size,
            padded // len(group.traces), kind=OperatorType.LM_HEAD)

    def __call__(self, hidden_states):
        if (len(hidden_states.shape) != 2 or hidden_states.shape[-1] != self.hidden_size
                or hidden_states.dtype not in ("bf16", "fp16")):
            raise ValueError("TP logits source requires 16-bit selected hidden rows")
        if hidden_states.dtype == "fp16" and self.model_execution_version in ("vllm_0_18_0", "vllm_0_27_1"):
            raise NotImplementedError("FP16 TP logits require the ordinary0.11 or0.30 source")
        logits, _ = self.lm_head(hidden_states)
        rows, shard = logits.shape
        # The network writes the raw rank-major buffer along dimension0;
        # the API's requested last-dimension order is restored below.
        gathered = self.group.call(self.name + ":all-gather", logits,
            pool_name=self.pool_name, config=self.config, inplace=False, dim=0)
        moved = gathered.view_as_shape(len(self.group.traces), rows, shard).transpose(0, 1)
        if rows == 1:
            logits = moved.view_as_shape(rows, self.padded_vocab)
        else:
            node = self.node(OperatorType.VECTOR, {"elements": rows * self.padded_vocab,
                "rows": rows, "vocab": self.padded_vocab, "tensor_parallel_size": len(self.group.traces)},
                logits.dtype, "vllm_logits_gather_reorder", {
                    "source_component": self.source_component, "model_execution_version": self.model_execution_version})
            logits = self.trace.call(node, (moved,), shape=(rows, self.padded_vocab), dtype=logits.dtype)
        return logits if self.padded_vocab == self.vocab_size else logits.narrow(1, 0, self.vocab_size)


class SymbolicGreedy(SymbolicOperator):
    """Version-bound logits preparation, optionally followed by plain greedy."""
    def __call__(self, logits, *, model_execution_version="vllm_0_30_0", sample_logits=True,
                 copy_dispatch=None, maca_copy_runtime_source=None):
        if type(sample_logits) is not bool:
            raise TypeError("greedy sample_logits must be boolean")
        rows, vocab = logits.shape
        versions = {"vllm_0_30_0": "vllm_0_30", "vllm_0_11_0": "vllm_0_11",
                    "vllm_0_18_0": "vllm_0_18",
                    "vllm_0_24_0": "vllm_0_24",
                    "vllm_0_27_1": "vllm_0_27_1"}
        if model_execution_version not in versions:
            raise ValueError("symbolic greedy requires its declared source version")
        if maca_copy_runtime_source is not None:
            if model_execution_version != "vllm_0_24_0" or copy_dispatch is not None:
                raise ValueError("MACA runtime Copy requires0.24 sampler without separate dispatch facts")
            copy_dispatch = _maca_native_copy_dispatch(logits, maca_copy_runtime_source)
        version = versions[model_execution_version]
        source = version + "_plain_greedy_" + logits.dtype
        binding = {"source_component": version + "_symbolic_plain_greedy"}
        if logits.dtype not in ("bf16", "fp16") or (logits.dtype == "fp16" and model_execution_version in ("vllm_0_18_0", "vllm_0_27_1")):
            raise NotImplementedError("ordinary greedy source requires its supported 16-bit logits")
        node = self.node(OperatorType.VECTOR, {"elements": rows * vocab, "rows": rows, "vocab": vocab},
            logits.dtype, "vllm_logits_fp32_cast", {**binding, "sampling_source": version + "_plain_sampler_" + logits.dtype,
                "copy_input_contiguous": logits.is_contiguous,
                **({"copy_dispatch": copy_dispatch} if copy_dispatch is not None else {})})
        if copy_dispatch is not None and not logits.is_contiguous:
            raise NotImplementedError("explicit copy dispatch requires contiguous logits")
        logits_fp32 = self.trace.call(node, (logits,), shape=logits.shape, dtype="fp32")
        if not sample_logits:
            return logits_fp32
        # CANN 8.5.1 emits an INT32 reduction and an internal widening Cast
        # for the public INT64 torch.argmax result. Both share one aclnnArgMax.
        native_argmax = (model_execution_version == "vllm_0_18_0" and logits.is_contiguous and logits_fp32.is_contiguous
                         and vocab >= 8192 and (rows * vocab <= 2**31 - 1 if type(rows) is int
                             else self.trace._sequence_ports.int32_logits))
        node = self.node(OperatorType.VECTOR, {"elements": rows * vocab, "rows": rows, "vocab": vocab},
            "fp32", "vllm_plain_greedy_sample", {**binding, "sampling_source": source,
                "stage": "aclnn_argmax_v2" if native_argmax else "argmax"})
        sampled = self.trace.call(node, (logits_fp32,), shape=(rows,), dtype="int32" if native_argmax else "int64")
        if native_argmax:
            node = self.node(OperatorType.VECTOR, {"elements": rows, "rows": rows, "vocab": vocab},
                "int32", "vllm_plain_greedy_sample", {**binding, "sampling_source": source,
                    "stage": "aclnn_argmax_index_int64"})
            sampled = self.trace.call(node, (sampled,), shape=(rows,), dtype="int64")
        node = self.node(OperatorType.VECTOR, {"elements": rows, "rows": rows, "vocab": vocab},
            "int64", "vllm_plain_greedy_sample", {**binding, "sampling_source": source, "stage": "output_int32"})
        output = self.trace.call(node, (sampled,), shape=(rows,), dtype="int32")
        return output.view_as_shape(rows, 1)


# Capture the real geometry constructor/validator owner once. Unknown
# constructor, validator or owner-global changes use the ordinary constructor.
_NODE_GEOMETRY_VALIDATION = (
    OperatorNode, dict(vars(OperatorNode)),
    tuple((function, function.__code__, function.__defaults__,
        None if function.__kwdefaults__ is None else dict(function.__kwdefaults__))
        for function in (OperatorNode.__init__, OperatorNode.__post_init__, OperatorNode.with_attributes)),
    OperatorNode.__post_init__.__globals__, dict(OperatorNode.__post_init__.__globals__))


"""Append this class to traced_operators.py; original SymbolicV4KVInsert stays unchanged."""


class SymbolicDSparkPartialContextInsert(SymbolicV4KVInsert):
    """Full six-row DSpark context insert with a declared valid cache prefix.

    Actual Q/KV/positions/RoPE and INT64 slot-tensor ports are preserved.
    Logical slots declare the prefix scenario; native physical pages are unbound.
    """

    def __init__(self, trace, name, pool_name, model, *, tp_size, cache,
                 slot_mapping, slot_tensor, valid_token_count):
        if (type(valid_token_count) is not int or not 1 <= valid_token_count <= 6
                or type(tp_size) is not int or tp_size != 8
                or model.num_attention_heads % tp_size
                or model.num_attention_heads // tp_size not in (8, 16)
                or model.head_dim != 512 or model.qk_rope_head_dim != 64):
            raise NotImplementedError("DSpark partial context insert requires TP8, localheads8/16,512/64 and prefix1..6")
        if (not isinstance(slot_mapping, tuple) or len(slot_mapping) != 6
                or any(type(slot) is not int for slot in slot_mapping)
                or any(slot < 0 for slot in slot_mapping[:valid_token_count])
                or any(slot != -1 for slot in slot_mapping[valid_token_count:])):
            raise ValueError("DSpark context slots require six rows: valid prefix then exact -1 tail")
        trace._check_tensor(slot_tensor)
        if slot_tensor.shape != (6,) or slot_tensor.dtype != "int64":
            raise ValueError("DSpark partial context insert requires its actual INT64 six-slot tensor")
        # Reuse the unchanged ordinary owner's cache/model/slot-bound checks.
        # Only the valid prefix is passed to that all-valid constructor; its
        # runtime call below still sees and validates the complete six rows.
        super().__init__(trace, name, pool_name, model, tp_size=tp_size,
            cache=cache, slot_mapping=slot_mapping[:valid_token_count], slot_tensor=None)
        self.slots = slot_mapping
        self.slot_tensor = slot_tensor
        self.valid_token_count = valid_token_count

    def node(self, kind, shape, dtype, variant, attributes=None):
        if (kind is not OperatorType.KV_UPDATE or variant != "dsv4_qnorm_rope_kv_insert"
                or dtype != "bf16" or shape["seq_len"] != 6
                or attributes is None
                or attributes["source_component"] != "vllm_0_30_symbolic_v4_swa_insert"):
            raise ValueError("DSpark partial writer must retain the original six-row fused source operation")
        return super().node(kind, shape, dtype, variant, {
            **attributes,
            "mathematical_program": "vllm_0_30_dspark_partial_context_insert_v1",
            "valid_token_count": self.valid_token_count,
            "slot_mapping_all_valid": self.valid_token_count == 6,
            "symbolic_slot_mapping": self.slots,
            "symbolic_valid_cache_write_slots": self.slots[:self.valid_token_count],
            "slot_mapping_scope": "declared_logical_valid_prefix_not_native_physical_pages",
        })
