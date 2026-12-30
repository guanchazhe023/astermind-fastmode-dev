"""Public PhysicalKernelPlan prediction entry point."""

from collections import OrderedDict
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from itertools import repeat
from typing import Mapping

from astermind.engine.compute.uni3sim.src.serving._reuse import _BYPASS_REUSE, check_serving_options
from astermind.engine.compute.uni3sim.src.kernel.kernel_base import predict, prediction_equivalence_fields, compute_scope
from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import implementation_method
from astermind.engine.compute.uni3sim.src.serving.workload.source_checks_native import _integer_elements
from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import (KernelCoverage, Preflight, Unsupported, identify_kernel,
    prediction_conditions, preflight_kernels, require_binding)
from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import (
    PredictionPreparation, _config_matcher, _kernel_records, prediction_cache_scope,
    public_resource_input_observation_active,
)
from astermind.engine.compute.uni3sim.src.kernel.memory_flash_attention import fa3_sparse_mla_roofline_operand_key
from astermind.engine.compute.uni3sim.src.kernel.launch_config.flash_attn_workload import DENSE_FLASHMLA_PREFIXES
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelCost, KernelSpec, PhysicalTransferConfig
from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import (memory_prediction_source_epoch, memory_prediction_source_scope,
    prediction_memory_program_reuse, bound_prediction_numeric_reuse_key)

from .physical_kernel_plan import PhysicalKernelPlan, hardware_for_call, ordered_unbound_submissions


_NONE_CONTRACT = ("none",)
# One frozen contract shape per concrete type, resolved once by the same
# ordered predicate chain the shapes are defined by.  The chain is a function
# of the type alone, so caching its answer cannot change any frozen contract.
_CONTRACT_FREEZERS: dict = {}
_CONTRACT_DATACLASS_FIELD_NAMES: dict = {}
_UNBOUND_KERNEL_FIELDS = tuple(item.name for item in fields(KernelSpec) if item.name != "source_launches")
_NETWORK_TRANSFER_FIELDS = tuple(item.name for item in fields(PhysicalTransferConfig) if item.name != "scale_up")
_LEGACY_TRANSFER_FIELDS = tuple(name for name in _NETWORK_TRANSFER_FIELDS
    if name not in ("port_bandwidth_bytes_s", "port_latency_ns"))
_PLAN_GROUP_ORDER_SOURCE = (PhysicalKernelPlan.topological_order, PhysicalKernelPlan.topological_order.__code__)
_PLAN_GROUP_HARDWARE_SOURCE = (hardware_for_call, hardware_for_call.__code__)


def _canonical_submission_order(hardware_by_id):
    return (type(hardware_by_id) is dict
            and PhysicalKernelPlan.topological_order is _PLAN_GROUP_ORDER_SOURCE[0]
            and PhysicalKernelPlan.topological_order.__code__ is _PLAN_GROUP_ORDER_SOURCE[1]
            and hardware_for_call is _PLAN_GROUP_HARDWARE_SOURCE[0]
            and hardware_for_call.__code__ is _PLAN_GROUP_HARDWARE_SOURCE[1])


def _freeze_none(value):
    del value
    return _NONE_CONTRACT


def _freeze_enum(value):
    kind = type(value)
    return (
        "enum",
        kind.__module__,
        kind.__qualname__,
        freeze_contract_value(value.value),
    )


def _freeze_bool(value):
    return ("bool", value)


def _freeze_int(value):
    return ("int", value)


def _freeze_float(value):
    return ("float", value.hex())


def _freeze_str(value):
    return ("str", value)


def _freeze_mapping(value):
    keys = tuple(value)
    if any(not isinstance(key, str) for key in keys):
        raise TypeError(
            "kernel cost memo mappings require string keys")
    return (
        "mapping",
        tuple(
            (key, freeze_contract_value(value[key]))
            for key in sorted(keys)
        ),
    )


def _freeze_tuple(value):
    # Native shape/index tuples need no per-element type dispatch. Subclasses
    # retain ordinary iteration and mixed values retain their exact type tags.
    if type(value) is tuple and _integer_elements(value):
        return ("tuple", tuple(zip(repeat("int"), value)))
    # A uniform ownership mask can reuse a single immutable tag. Check
    # identity for every row so 0/1 and bool keep distinct contracts.
    if (type(value) is tuple and value and type(value[0]) is bool
            and bool in _CONTRACT_FREEZERS and _CONTRACT_FREEZERS[bool] is _freeze_bool):
        flag = value[0]
        if all(item is flag for item in value):
            return ("tuple", (_freeze_bool(flag),) * len(value))
    return ("tuple", tuple(freeze_contract_value(item) for item in value))


def _freeze_list(value):
    return ("list", tuple(freeze_contract_value(item) for item in value))


def _freeze_dataclass(value, *, freeze_child=None):
    kind = type(value)
    if kind in _CONTRACT_DATACLASS_FIELD_NAMES:
        names = _CONTRACT_DATACLASS_FIELD_NAMES[kind]
    else:
        names = tuple(field.name for field in fields(value))
        _CONTRACT_DATACLASS_FIELD_NAMES[kind] = names
    if kind is KernelSpec and value.source_launches is None:
        # Keep the historical unbound contract (also the persisted artifact
        # digest). A bound program always contributes its complete recipe.
        names = _UNBOUND_KERNEL_FIELDS
    elif kind is PhysicalTransferConfig and value.scale_up is None:
        # The historical transfer has no deployment-defined port service.
        # Explicit networks retain both the rate and the optional startup.
        names = _LEGACY_TRANSFER_FIELDS if value.port_bandwidth_bytes_s is None else _NETWORK_TRANSFER_FIELDS
    if freeze_child is None:
        freeze_child = freeze_contract_value
    return (
        "dataclass",
        kind.__module__,
        kind.__qualname__,
        tuple(
            (name, freeze_child(getattr(value, name)))
            for name in names
        ),
    )


def _resolve_contract_freezer(value):
    """Pick the frozen contract shape for one concrete type, in chain order."""

    if value is None:
        return _freeze_none
    if isinstance(value, Enum):
        return _freeze_enum
    if isinstance(value, bool):
        return _freeze_bool
    if isinstance(value, int):
        return _freeze_int
    if isinstance(value, float):
        return _freeze_float
    if isinstance(value, str):
        return _freeze_str
    if isinstance(value, Mapping):
        return _freeze_mapping
    if isinstance(value, tuple):
        return _freeze_tuple
    if isinstance(value, list):
        return _freeze_list
    if is_dataclass(value) and not isinstance(value, type):
        return _freeze_dataclass
    raise TypeError(
        "kernel cost memo cannot freeze contract value of type "
        f"{type(value).__name__}")


def freeze_contract_value(value):
    """Build an exact hash key from an immutable production contract."""

    kind = type(value)
    if kind in _CONTRACT_FREEZERS:
        return _CONTRACT_FREEZERS[kind](value)
    freezer = _resolve_contract_freezer(value)
    _CONTRACT_FREEZERS[kind] = freezer
    return freezer(value)


def _contract_cache_key(value):
    """Return the exact immutable contract used for run-local reuse."""

    return freeze_contract_value(value)


def _prediction_class_key(kernel_spec: KernelSpec):
    """Return the frozen contract that names this spec's prediction class.

    Most families are identified by their exact contract. A family that
    declares canonical equivalence fields reads part of its contract only
    through reductions coarser than the field itself, so every spec in one
    physical class is frozen as the canonical member and shares one
    prediction.  The substitution happens on the frozen contract, so the key
    is exactly the one the canonical spec would have produced.
    """

    return _freeze_prediction_class(kernel_spec, prediction_equivalence_fields(kernel_spec))


def _freeze_prediction_class(kernel_spec, substitutions):
    if substitutions is None:
        return _contract_cache_key(kernel_spec)
    return (
        "dataclass",
        type(kernel_spec).__module__,
        type(kernel_spec).__qualname__,
        tuple(
            (
                field.name,
                freeze_contract_value(
                    substitutions[field.name] if field.name in substitutions
                    else getattr(kernel_spec, field.name)),
            )
            for field in fields(kernel_spec)
            if field.name != "source_launches" or kernel_spec.source_launches is not None
        ),
    )


class SourceStageRecipes:
    """Run-local, bounded source descriptions without prices or memory bindings."""

    def __init__(self):
        self._stages = OrderedDict()

    def bind(self, spec, attached, hardware):
        # Retain the typed operands with their child specs. Always run
        # selection on the current hardware and check every ordered launch.
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
        if type(spec) is not KernelSpec or type(hardware) is not HWSpec:
            _check_mtp_launches(_mtp_request(spec), attached, hardware)
            return _stage_specs(spec, attached, hardware)
        key = (id(spec), id(attached), id(hardware))
        operation = spec.attributes["operation"]
        conditions = (memory_prediction_source_epoch(),
                      hardware.num_compute_units if operation in ("stack", "argmax") else None,
                      hardware.max_threads_per_unit if operation == "argmax" else None)
        if key in self._stages:
            parent, launches, target, saved, records, request, stages = self._stages[key]
            if (parent is spec and launches is attached and target is hardware
                    and saved == conditions and _config_matcher()(records)):
                _check_mtp_launches(request, attached, hardware)
                self._stages.move_to_end(key)
                return stages
            del self._stages[key]
        request = _mtp_request(spec)
        _check_mtp_launches(request, attached, hardware)
        freeze_contract_value((spec, attached))
        stages = _stage_specs(spec, attached, hardware)
        records = _kernel_records((spec, attached, request, stages))
        if records is not None:
            self._stages[key] = (spec, attached, hardware, conditions, records, request, stages)
            if len(self._stages) > 256:
                self._stages.popitem(last=False)
        return stages


class KernelCostMemo:
    """Run-local structure with prices scoped to one plan invocation.

    The engineering capacity limits metadata retention; eviction recomputes
    the unchanged predictor and never removes a PhysicalKernelPlan call.
    """

    @check_serving_options
    def __init__(self, max_entries: int = 4096, *, stage_recipes=None):
        if type(max_entries) is not int:
            raise TypeError("kernel cost memo max_entries must be a positive int")
        if max_entries <= 0:
            raise ValueError("kernel cost memo max_entries must be a positive int")
        if stage_recipes is not None and type(stage_recipes) is not SourceStageRecipes:
            raise TypeError("source stage reuse requires a run-local recipe owner")
        self.stage_recipes = stage_recipes
        self._max_entries = max_entries
        self._predictions = OrderedDict()
        self._numeric_predictions = OrderedDict()
        self._preparation = None
        self._execution_specs = OrderedDict()
        self._execution_source_epoch = None
        self._cache_ports = None
        self._hardware_objects = {}
        self._contract_keys_by_spec_identity = OrderedDict()
        self._class_sources = OrderedDict()
        self._in_plan = False
        self._hit_count = 0
        self._miss_count = 0

    def _clear_plan_values(self):
        self._in_plan = False
        self._predictions.clear()
        self._numeric_predictions.clear()
        self._hardware_objects.clear()
        self._contract_keys_by_spec_identity.clear()

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def entry_count(self) -> int:
        return len(self._predictions)

    @property
    def contract_key_entry_count(self) -> int:
        return len(self._contract_keys_by_spec_identity)

    @property
    def hit_count(self) -> int:
        return self._hit_count

    @property
    def miss_count(self) -> int:
        return self._miss_count

    def _current_execution_specs(self, epoch):
        if self._execution_source_epoch is not epoch:
            self._preparation = PredictionPreparation()
            self._execution_specs.clear()
            self._class_sources.clear()
            self._execution_source_epoch = epoch
        return self._execution_specs

    def _plan_class_key(self, spec):
        # Recheck the predictor's declaration for this plan. Save only
        # unchanged native fields, never a projection from a previous plan.
        substitutions = prediction_equivalence_fields(spec)
        if substitutions is not None and (type(substitutions) is not dict
                or any(type(name) is not str for name in substitutions)):
            return _freeze_prediction_class(spec, substitutions)
        names = () if substitutions is None else tuple(substitutions)

        # One-off shapes need no source walk. On recurrence retain the
        # mutable edges, including dictionaries behind read-only views.
        sources = self._class_sources
        identity = id(spec)
        if identity in sources:
            original, records, previous, key = sources[identity]
            if original is not spec:
                raise RuntimeError("kernel prediction source identity collision")
            sources.move_to_end(identity)
            if records is not None and names == previous and _config_matcher()(records):
                if not names:
                    return key
                current = tuple(
                    (name, freeze_contract_value(substitutions[name])) if value is None else (name, value)
                    for name, value in key[3])
                return (*key[:3], current)
            records = _kernel_records(spec)
        else:
            records = None
            if len(sources) >= min(512, self._max_entries):
                sources.popitem(last=False)
        key = _freeze_prediction_class(spec, substitutions)
        template = key if records is not None else None
        if template is not None and names:
            template = (*key[:3], tuple(
                (name, None if name in names else value) for name, value in key[3]))
        sources[identity] = spec, records, names, template
        return key

    def predict(
        self,
        kernel_spec: KernelSpec,
        hardware,
        method: str,
        *,
        memory_bindings=None,
        equivalent_call_count: int = 1,
    ) -> KernelCost:
        if not isinstance(kernel_spec, KernelSpec):
            raise TypeError("kernel cost memo requires KernelSpec")
        if (isinstance(equivalent_call_count, bool)
                or not isinstance(equivalent_call_count, int)):
            raise TypeError(
                "equivalent kernel call count must be an integer")
        if equivalent_call_count <= 0:
            raise ValueError(
                "equivalent kernel call count must be positive")
        hardware_identity = id(hardware)
        if hardware_identity in self._hardware_objects:
            if self._hardware_objects[hardware_identity] is not hardware:
                raise RuntimeError(
                    "kernel cost memo hardware identity collision")
        else:
            self._hardware_objects[hardware_identity] = hardware
        if self._in_plan and type(kernel_spec) is KernelSpec:
            # A mixed plan can submit the same immutable spec for many
            # different tensors. Freeze each binding below on every call.
            contract_key = self.contract_key(kernel_spec, bound=memory_bindings is not None)
        elif memory_bindings is not None:
            # Bound programs retain exact geometry and source identities, even
            # where an unbound predictor declares a coarser physical class.
            contract_key = _contract_cache_key(kernel_spec)
        else:
            contract_key = _prediction_class_key(kernel_spec)
        key = (
            method,
            hardware_identity,
            contract_key,
            freeze_contract_value(memory_bindings),
            fa3_sparse_mla_roofline_operand_key(kernel_spec, hardware, memory_bindings, method),
            memory_prediction_source_epoch(),
        )
        if key in self._predictions:
            self._predictions.move_to_end(key)
            self._hit_count += equivalent_call_count
            return self._predictions[key]
        with prediction_memory_program_reuse(execution_cache=self._current_execution_specs(key[-1])):
            projection = (None if memory_bindings is None else
                bound_prediction_numeric_reuse_key(kernel_spec, hardware, memory_bindings, method))
            numeric_key = None if projection is None else (method,hardware_identity,contract_key,projection,key[-1])
            reused = numeric_key is not None and numeric_key in self._numeric_predictions
            if reused:
                self._numeric_predictions.move_to_end(numeric_key)
                prediction = self._numeric_predictions[numeric_key]
            else:
                prediction = _predict_with_memory(kernel_spec, hardware, method, memory_bindings)
                if not isinstance(prediction, KernelCost):
                    raise TypeError("kernel_base.predict must return KernelCost")
                if numeric_key is not None:
                    self._numeric_predictions[numeric_key] = prediction
                    if len(self._numeric_predictions) > self._max_entries:
                        self._numeric_predictions.popitem(last=False)
        if not isinstance(prediction, KernelCost):
            raise TypeError(
                "kernel_base.predict must return KernelCost")
        self._predictions[key] = prediction
        if len(self._predictions) > self._max_entries:
            self._predictions.popitem(last=False)
        self._miss_count += 0 if reused else 1
        self._hit_count += equivalent_call_count if reused else equivalent_call_count - 1
        return prediction

    def contract_key(self, kernel_spec: KernelSpec, *, bound=False):
        if not isinstance(kernel_spec, KernelSpec):
            raise TypeError("kernel cost memo requires KernelSpec")
        identity = id(kernel_spec), bound
        if identity in self._contract_keys_by_spec_identity:
            retained, contract_key = (
                self._contract_keys_by_spec_identity[identity])
            if retained is not kernel_spec:
                raise RuntimeError(
                    "kernel cost memo KernelSpec identity collision")
            self._contract_keys_by_spec_identity.move_to_end(identity)
            return contract_key
        if bound:
            contract_key = _contract_cache_key(kernel_spec)
        elif (self._in_plan and type(kernel_spec) is KernelSpec
                and kernel_spec.source_launches is None and not public_resource_input_observation_active()):
            contract_key = self._plan_class_key(kernel_spec)
        else:
            contract_key = _prediction_class_key(kernel_spec)
        self._contract_keys_by_spec_identity[identity] = (
            kernel_spec, contract_key)
        if len(self._contract_keys_by_spec_identity) > self._max_entries:
            self._contract_keys_by_spec_identity.popitem(last=False)
        return contract_key


def _predict_with_memory(kernel_spec, hardware, method, memory_bindings):
    if memory_bindings is None:
        return predict(kernel_spec, hardware, method)
    return predict(kernel_spec, hardware, method, memory_bindings=memory_bindings)


def _detached_source_launches(call):
    """True when timing the bare KernelSpec could discard a submitted stage."""
    stages = call.source_launches
    spec = call.kernel_spec
    return (stages is not None and spec.source_launches is None
        and not (len(stages) == 1 and stages[0][1] in (spec.launch, spec.transfer)))


def _mtp_request(spec):
    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import KernelRequest

    operation = spec.attributes["operation"]
    source = {**spec.attributes, "source_component": "vllm_0_30_symbolic_mtp_eager"}
    if operation in ("copy", "cast_ids", "cast_fp32", "fill", "argmax"):
        source.update(source_geometry_program="vllm_0_30_torch_2_13_cuda_source",
            source_geometry_input_contiguous=() if operation == "fill" else (True,),
            source_geometry_output_contiguous=True)
    return KernelRequest(spec.kind, spec.variant, spec.shape, spec.dtype, deployment=source)


def _check_mtp_launches(request, attached, hardware):
    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import select_source_submissions

    if select_source_submissions(request, hardware) != attached:
        raise ValueError("attached MTP launch disagrees with the declared operation and operand extents")


def _source_sidecar_specs(call, hardware, *, recipes=None):
    if not _detached_source_launches(call):
        return None

    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import selected_source_launches, select_prepared_bf16_expert_stages

    spec, attached = call.kernel_spec, call.source_launches
    # These predictors already own a fully specified recipe. An explicit
    # attachment is equivalent only if every actual launch matches in order.
    if attached == selected_source_launches(spec, hardware):
        return None
    if (spec.kind is KernelType.FLASH_ATTN and spec.variant == "mla_decode"
            and any(launch.algorithm.startswith(DENSE_FLASHMLA_PREFIXES) for _, launch in attached)):
        from astermind.engine.compute.uni3sim.src.kernel.launch_config.select_launch_config import source_launch_function
        bind = source_launch_function(spec.hardware_id, "dense_flashmla_stage_specs")
        return bind(spec, attached, hardware)
    if spec.kind is KernelType.FUSED_MOE:
        bf16 = select_prepared_bf16_expert_stages(spec, hardware)
        if bf16 and tuple((role, child.transfer or child.launch) for role, child in bf16) == attached:
            return None
        if spec.variant == "routed_experts" and spec.attributes["routed_weight_dtype"] == "bf16":
            from astermind.engine.compute.uni3sim.src.kernel.fused_moe_physical_specs import bound_bf16_expert_stage_specs
            return bound_bf16_expert_stage_specs(spec, attached)
    if spec.variant == "vllm_mtp_eager":
        if recipes is not None:
            return recipes.bind(spec, attached, hardware)
        _check_mtp_launches(_mtp_request(spec), attached, hardware)
    return _stage_specs(spec, attached, hardware)


def _stage_specs(spec, attached, hardware):
    """Derive child operands for a checked, ordered source submission."""
    result = []
    for role, launch in attached:
        if isinstance(launch, PhysicalTransferConfig):
            child = KernelSpec(KernelType.MEMCPY, spec.hardware_id, transfer=launch)
        elif spec.variant == "vllm_mtp_eager" and role == "indices_long":
            child = KernelSpec(KernelType.VECTOR, spec.hardware_id, {"element_count": spec.shape["rows"]},
                "int32", "elementwise", launch=replace(launch, execution_variant="elementwise"),
                attributes={"operation": "cast_int32_int64", "reads": 1, "writes": 1,
                    "tensor_iterator_source": "pytorch_2_13_sm90"})
        elif spec.variant == "vllm_mtp_eager" and role == spec.attributes["operation"]:
            from astermind.engine.compute.uni3sim.src.kernel.model_contract import MTP_EAGER_CONTROL_OPERATIONS

            if role in ("cast_ids", "gather", "scatter", "unary", "subtract", "stack", *MTP_EAGER_CONTROL_OPERATIONS):
                attributes = spec.attributes
                if role == "stack":
                    attributes = {**attributes, "source_num_compute_units": int(hardware.num_compute_units)}
                child = replace(spec, attributes=attributes, launch=replace(launch, execution_variant=spec.variant),
                    execution_support="supported", unsupported_reason=None)
            elif (role == "argmax" and "source_argmax_zero_offset" in spec.attributes
                    and spec.shape["width"] >= 8192 and spec.shape["width"] % 128 == 0
                    and (spec.dtype == "bf16" or launch.grid[1] > 1)):
                attributes = {**spec.attributes, "source_num_compute_units": int(hardware.num_compute_units),
                    "source_max_threads_per_unit": int(hardware.max_threads_per_unit)}
                child = replace(spec, attributes=attributes, launch=replace(launch, execution_variant=spec.variant),
                    execution_support="supported", unsupported_reason=None)
            elif role == "fill" and launch.algorithm in ("pytorch_2_13_sm90_fill_int32", "pytorch_2_13_sm90_fill_fp32"):
                child = KernelSpec(KernelType.VECTOR, spec.hardware_id, {"element_count": spec.shape["element_count"]},
                    spec.dtype, "elementwise", launch=replace(launch, execution_variant="elementwise"),
                    attributes={"operation": "fill", "reads": 0, "writes": 1})
            elif role == "cast_fp32":
                # The contiguous MTP cast submits the same TensorIterator
                # conversion as the sampler. Preserve its source identity.
                shape = {name: spec.shape[name] for name in ("rows", "element_count", "dtype_bytes")}
                shape["vocab"] = spec.shape["width"]
                child = KernelSpec(KernelType.VECTOR, spec.hardware_id, shape, spec.dtype, "vllm_logits_fp32_cast",
                    launch=replace(launch, execution_variant="vllm_logits_fp32_cast"),
                    attributes={"sampling_source": "vllm_0_30_symbolic_mtp_eager", "copy_input_contiguous": True})
            else:
                # The remaining eager helpers own logical work only.
                child = spec
        else:
            child = None
        result.append((role, launch, child))
    return tuple(result)


def _sidecar_gap(call, method, role, launch):
    spec = call.kernel_spec
    reason = f"no stage-local operand specification for {role!r} ({launch.algorithm})"
    if spec.kind is KernelType.FUSED_MOE and role.startswith("chunk_") and role.endswith(("_w1", "_w2")):
        reason = f"{role} requires per-expert token counts for this chunk; only whole-call counts are available"
    return Unsupported(spec.kind, spec.variant, spec.hardware_id, method,
        "model_missing", reason,
        dtype=spec.dtype, shape=spec.shape, implementation=launch.algorithm,
        location=f"{call.call_id}/{role}", deployment=prediction_conditions(spec))


def _price_sidecar(call, stages, method, evaluate):
    from astermind.engine.compute.uni3sim.src.kernel.predictors.common import sum_serial_kernel_costs

    if (method == "two_step" and tuple(role for role, _, _ in stages) == ("argmax_semaphore_memset_zero", "argmax")
            and stages[1][2] is not None and stages[1][2].launch is not None
            and stages[1][2].launch.algorithm in (
                "pytorch_2_13_sm90_argmax_float_long", "pytorch_2_13_sm90_argmax_bfloat16_long")):
        # These reduction models already price the source semaphore write.
        try:
            combined = evaluate(stages[1][2])
        except Unsupported as error:
            raise error.at(f"{call.call_id}/argmax") from error
        zero = combined.t_per_group["stream_memset_zero_device_write"]
        return replace(combined, t_per_group={
            "argmax_semaphore_memset_zero": zero, "argmax": combined.t_total_s - zero})

    parts = []
    for role, launch, child in stages:
        if child is None:
            raise _sidecar_gap(call, method, role, launch)
        try:
            prediction = evaluate(child)
        except Unsupported as error:
            raise error.at(f"{call.call_id}/{role}") from error
        if (call.kernel_spec.variant == "vllm_mtp_eager" and role == "indices_long"
                and prediction.diagnostics is not None and prediction.diagnostics.pipeline is not None):
            # The serial submission summary retains cast time and resources.
            # Its pipeline timeline is local to the independently priced cast.
            diagnostics = prediction.diagnostics
            prediction = replace(prediction, diagnostics=replace(diagnostics, pipeline=None,
                limitations=(*diagnostics.limitations, "index_widening_pipeline_is_stage_local")))
        parts.append((role, prediction))
    if len(parts) == 1:
        role, prediction = parts[0]
        return replace(prediction, t_per_group={role: prediction.t_total_s}, bottleneck_group=role)
    return sum_serial_kernel_costs(parts)


def _bound_fp8_source_call(call):
    kernel = call.kernel_spec
    return (call.source_launches is not None
        and kernel.kind is KernelType.FUSED_MOE and kernel.variant == "routed_experts"
        and kernel.attributes["routed_weight_dtype"] == "fp8"
        and "mathematical_program" in kernel.attributes
        and kernel.attributes["mathematical_program"] in ("block_fp8_swiglu_v1", "block_fp8_replicated_ep_swiglu_v1"))


def _logical_v3_experts(call, method):
    # V3 already exposes its full mathematical boundary. The physical
    # recipe only supplies the two implementation-aware models.
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.block_fp8_gemm import VLLM027_EXPERT_QUANT
    return method == "operator_roofline" and call.source_launches[0][1].algorithm == VLLM027_EXPERT_QUANT


def _fp8_diagnostics(predictions, scope, gaps):
    from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionDiagnostics
    compute = {}
    memory = []
    access_classes = []
    limitations = [scope, *gaps]
    for role, prediction in predictions:
        if prediction.diagnostics is None:
            continue
        if prediction.diagnostics.support_level == "aggregate_only":
            limitations.append(f"fp8_expert_stage/{role}/aggregate_only")
        for resource, seconds in prediction.diagnostics.compute_time_s.items():
            compute[resource] = (compute[resource] if resource in compute else 0.0) + seconds
        memory.extend(prediction.diagnostics.memory)
        access_classes.extend(prediction.diagnostics.memory_access_classes)
        for limitation in prediction.diagnostics.limitations:
            if limitation not in limitations:
                limitations.append(limitation)
    return PredictionDiagnostics(
        compute_time_s=compute,
        memory=tuple(memory),
        memory_access_classes=tuple(access_classes),
        memory_arbitration=(),
        pipeline=None,
        critical_path=tuple(role for role, _ in predictions),
        support_level="partial",
        limitations=tuple(limitations))


def _predict_bound_fp8_source_call(call, predict_stage, *, shared_expert_quantizer_in_flight=False):
    from astermind.engine.compute.uni3sim.src.kernel.fused_moe_physical_specs import build_bound_fp8_expert_stage_specs
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelCost
    stages = build_bound_fp8_expert_stage_specs(call.kernel_spec, call.source_launches)
    predictions = []
    for index, (role, spec) in enumerate(stages):
        if role == "w1" and shared_expert_quantizer_in_flight:
            spec = replace(spec, attributes={**spec.attributes, "shared_expert_quantizer_in_flight": True})
        try:
            prediction = predict_stage(spec)
        except Unsupported as error:
            raise error.at(f"{call.call_id}/{role}", plan_progress={
                "completed": index, "unchecked": len(stages) - index - 1,
            }) from error
        predictions.append((role, prediction))
    per_group = {f"fp8_expert/{role}": prediction.t_total_s
        for role, prediction in predictions}
    per_resource = {}
    for _, prediction in predictions:
        for role, seconds in prediction.t_per_resource.items():
            per_resource[role] = (per_resource[role] if role in per_resource else 0.0) + seconds
    bottleneck = max(predictions, key=lambda item: item[1].t_total_s)[0]
    return KernelCost(
        t_total_s=sum(prediction.t_total_s for _, prediction in predictions),
        t_per_group=per_group,
        t_launch_s=sum(prediction.t_launch_s for _, prediction in predictions),
        bottleneck_group=f"fp8_expert/{bottleneck}",
        t_per_resource=per_resource,
        diagnostics=_fp8_diagnostics(predictions,
            "fp8_expert_physical_stage_service",
            ("serial_stage_service_sum_not_device_utilization",)))


def _glm_shared_quantizer_overlaps_w1(routed_ready_s, shared_ready_s, quantizer_s):
    """Compare the two branch releases from the same input on the same rank."""
    return shared_ready_s <= routed_ready_s < shared_ready_s + quantizer_s


def _concurrent_w1_eligible(spec, hardware):
    return (hardware.supports_source_contract("sm90_block_fp8_concurrent_shared_quantizer")
            and spec.attributes["expert_parallel_size"] == 1
            and tuple(spec.shape[key] for key in ("tokens", "experts", "topk", "hidden", "intermediate"))
            == (2, 256, 8, 6144, 256))


def _price_glm_concurrent_w1(ordered_calls, predictions, hardware_by_id, evaluate):
    # Bound FP8 source stages are priced independently first. The DAG's add
    # joins the routed and shared expert outputs, so this pass can use both
    # branches regardless of the chosen topological traversal.
    calls = {call.call_id: call for call in ordered_calls}
    for join in ordered_calls:
        if join.kernel_spec.variant != "elementwise" or len(join.dependencies) != 2:
            continue
        parents = tuple(calls[name] for name in join.dependencies)
        routed = tuple(parent for parent in parents if _bound_fp8_source_call(parent))
        if len(routed) != 1:
            continue
        expert, = routed
        spec = expert.kernel_spec
        hardware = hardware_for_call(expert, hardware_by_id)
        if not _concurrent_w1_eligible(spec, hardware):
            continue
        down, = (parent for parent in parents if parent is not expert)
        if (down.kernel_spec.kind != KernelType.GEMM or len(down.dependencies) != 1
                or "trtllm_scale_1x128" not in predictions[down.call_id].t_per_group):
            continue
        silu = calls[down.dependencies[0]]
        if silu.kernel_spec.variant != "silu" or len(silu.dependencies) != 1:
            continue
        up = calls[silu.dependencies[0]]
        route = tuple(calls[name] for name in expert.dependencies
                      if calls[name].kernel_spec.variant == "dsv32_moe_route")
        if len(route) != 1 or len(route[0].dependencies) != 1:
            continue
        selector, = route
        router = calls[selector.dependencies[0]]
        if (router.kernel_spec.kind != KernelType.GEMM or up.kernel_spec.kind != KernelType.GEMM
                or not router.dependencies or up.dependencies != router.dependencies
                or any(call.rank != expert.rank for call in (down, silu, up, selector, router))):
            continue
        prefix = predictions[expert.call_id].t_per_group
        routed_ready = (predictions[router.call_id].t_total_s + predictions[selector.call_id].t_total_s
                        + prefix["fp8_expert/input_fp8_quant"] + prefix["fp8_expert/moe_fill"])
        shared_ready = predictions[up.call_id].t_total_s + predictions[silu.call_id].t_total_s
        quantizer = predictions[down.call_id].t_per_group["trtllm_scale_1x128"]
        if _glm_shared_quantizer_overlaps_w1(routed_ready, shared_ready, quantizer):
            predictions[expert.call_id] = _predict_bound_fp8_source_call(expert,
                lambda child: evaluate(child, hardware, "two_step", memory_bindings=None),
                shared_expert_quantizer_in_flight=True)


def preflight_physical_kernel_plan(plan: PhysicalKernelPlan, hardware_by_id: Mapping[str, object],
                          compute: str = "two_step", *, memory_backend=None) -> Preflight:
    """Check lowered computation without creating resource inputs or timing models."""
    method = implementation_method(compute)
    results = []
    no_op_locations = []
    calls = plan.logical_calls() if plan.block_repeats else plan.topological_order()
    if memory_backend is not None:
        calls = tuple(calls)
        from .attention_memory_bindings import fa3_plan_call_groups
        fa3_groups = fa3_plan_call_groups(calls)
    for call in calls:
        hardware = hardware_for_call(call, hardware_by_id)
        if memory_backend is not None:
            try:
                _check_external_call(call, hardware, method, fa3_groups, plan.block_repeats)
            except Unsupported as failure:
                results.append(KernelCoverage(call.call_id, identify_kernel(call.kernel_spec), None, failure))
                continue
        if _bound_fp8_source_call(call):
            from astermind.engine.compute.uni3sim.src.kernel.fused_moe_physical_specs import build_bound_fp8_expert_stage_specs

            requests = (((call.call_id, call.kernel_spec),) if _logical_v3_experts(call, method) else
                tuple((f"{call.call_id}/{role}", spec) for role, spec in
                    build_bound_fp8_expert_stage_specs(call.kernel_spec, call.source_launches)))
        elif (sidecar := _source_sidecar_specs(call, hardware)) is not None:
            for role, launch, child in sidecar:
                location = f"{call.call_id}/{role}"
                if child is None:
                    failure = _sidecar_gap(call, method, role, launch)
                    results.append(KernelCoverage(location, identify_kernel(call.kernel_spec), None, failure,
                        ((role, launch),), ((role, failure),)))
                else:
                    item = preflight_kernels(((location, child),), hardware, compute)
                    leaf, = item.calls
                    results.append(replace(leaf, source_launches=((role, launch),)))
                    no_op_locations.extend(item.no_op_locations)
            continue
        else:
            requests = ((call.call_id, call.kernel_spec),)
        coverage = preflight_kernels(requests, hardware, compute)
        results.extend(coverage.calls)
        no_op_locations.extend(coverage.no_op_locations)
    return Preflight(tuple(results), tuple(no_op_locations)).for_compute(compute)


def preflight_model_steps(model, deployment, steps, hardware_by_id, runtime_inputs,
                          *, launch_strategy, compute="two_step", embedding_token_ids_by_step=None):
    """Lower explicit representative schedules through the production graph path."""
    from astermind.engine.compute.uni3sim.src.serving.kernel_lowering import lower_operator_graph
    from astermind.engine.compute.uni3sim.src.serving.workload.traced_models import bind_ordinary_forward_source, build_step_operator_graph, source_devices

    runtime_inputs = bind_ordinary_forward_source(model, deployment.source, runtime_inputs)
    steps = tuple(steps)
    step_ids = {step.step_id for step in steps}
    if embedding_token_ids_by_step is None:
        embedding_token_ids_by_step = {}
    elif (not isinstance(embedding_token_ids_by_step, Mapping)
            or set(embedding_token_ids_by_step) - step_ids):
        raise ValueError("preflight token IDs must refer to the scheduled steps")
    reports = {}
    for step in steps:
        if step.step_id in reports:
            raise ValueError(f"duplicate preflight step ID {step.step_id!r}")
        try:
            inputs = runtime_inputs
            if step.step_id in embedding_token_ids_by_step:
                inputs = replace(runtime_inputs, embedding_token_ids=embedding_token_ids_by_step[step.step_id])
            workload = build_step_operator_graph(step, model, deployment.source, runtime_inputs=inputs.source,
                devices=source_devices(hardware_by_id))
            plan = lower_operator_graph(workload, deployment, hardware_by_id, launch_strategy=launch_strategy,
                model=model, runtime_inputs=inputs)
        except NotImplementedError as error:
            reports[step.step_id] = {
                "status": "plan_unavailable", "calls": [],
                "unchecked_calls": None, "reason": str(error),
            }
        else:
            reports[step.step_id] = {
                "status": "checked", "unchecked_calls": 0,
                **preflight_physical_kernel_plan(plan, hardware_by_id, compute).record(),
            }
    return reports


def _price_call(plan, completed, location, predict_call, *args, **kwargs):
    try:
        return predict_call(*args, **kwargs)
    except Unsupported as error:
        raise _plan_failure(plan, completed, location, error) from error


def _plan_failure(plan, completed, location, error):
    progress = {"completed": completed, "unchecked": len(plan.calls) - completed - 1,
                "scope": "materialized_physical_kernel_calls"}
    if plan.block_repeats:
        progress["logical_plan_calls"] = plan.logical_call_count
    if error.plan_progress is not None:
        progress["source_stages"] = error.plan_progress
    failure_location = error.location
    if failure_location is None:
        failure_location = location
    elif failure_location.startswith("kernel/"):
        failure_location = location + failure_location.removeprefix("kernel")
    return error.at(failure_location, plan_progress=progress)


@check_serving_options
@memory_prediction_source_scope()
def predict_physical_kernel_plan(plan: PhysicalKernelPlan, hardware_by_id: Mapping[str, object],
                        compute: str = "two_step",
                        memo: KernelCostMemo | None = None, *, memory_backend=None, residency=None):
    with compute_scope(compute):
        method = implementation_method(compute)
        if residency is not None:
            if method != "two_step" or memory_backend is not None or plan.block_repeats:
                raise ValueError("device LRU requires an expanded implementation-aware plan")
        return _predict_plan(plan, hardware_by_id, method, memo, memory_backend, residency=residency)


def _predict_plan(plan, hardware_by_id, method, memo, memory_backend, *, residency):
    if memo is not None and not isinstance(memo, KernelCostMemo):
        raise TypeError("kernel cost memo must be KernelCostMemo")
    if _BYPASS_REUSE.get():
        with prediction_cache_scope():
            return _predict_current_plan(plan, hardware_by_id, method, None, memory_backend, residency=residency)
    if memo is None:
        memo = KernelCostMemo()
    else:
        # A caller may have used the same memo to price individual calls.
        memo._clear_plan_values()
    try:
        preparation = None
        if memory_backend is None:
            memo._in_plan = type(memo) is KernelCostMemo and type(plan) is PhysicalKernelPlan
            memo._current_execution_specs(memory_prediction_source_epoch())
            preparation = memo._preparation
        with prediction_cache_scope(preparation=preparation):
            return _predict_current_plan(plan, hardware_by_id, method, memo, memory_backend, residency=residency)
    finally:
        # Retain only reusable structure, including after partial failures.
        memo._clear_plan_values()


def _price_unbound(spec, hardware, method, memo, prices, execution_specs, multiplicity):
    """Avoid building an equivalence key when no other submission could match.

    A common implementation and launch geometry only identify candidates.
    Distinct specs must still match on the predictor's full typed contract.
    Retain the hardware object alongside each key to protect its identity.
    """
    launch, transfer = spec.launch, spec.transfer
    # These are necessary conditions for equality, never a price key.
    # Expert relabeling requires a launch. The unlaunched expert program
    # keeps its exact histogram, and sparse attention keeps both lengths.
    # A split FlashAttention reducer may discard KV length, and embedding
    # may discard tensor rank, so leave those projections to their owners.
    if transfer is not None:
        geometry = (transfer.algorithm, transfer.operation, transfer.direction,
                    transfer.bytes, transfer.io_resources)
    elif launch is None:
        geometry = None
        if spec.kind is KernelType.FUSED_MOE:
            rank, counts = spec.attributes["expert_rank"], spec.attributes["tokens_per_expert"]
            if type(rank) is int and type(counts) is tuple and _integer_elements(counts):
                geometry = rank, counts
        elif spec.kind is KernelType.SPARSE_ATTN:
            q, kv = spec.shape["q_len"], spec.shape["kv_len"]
            if type(q) is int and type(kv) is int:
                geometry = q, kv
    else:
        geometry = (launch.algorithm, launch.grid, launch.block,
                    spec.shape["k"] if "k" in spec.shape else None,
                    spec.attributes["expert_rank"] if "expert_rank" in spec.attributes else None)
        if (spec.kind is KernelType.VECTOR and spec.variant == "vocab_parallel_embedding"
                and "source_owned_row_mask" in spec.attributes):
            # Shifted IDs can give the same number of local reads but a
            # different ordered stream. Group by actual row ownership. An
            # equal stream still requires the complete typed contract below.
            mask = spec.attributes["source_owned_row_mask"]
            if type(mask) is tuple and all(type(flag) is bool for flag in mask):
                geometry += (mask,)
    bucket = (method, id(hardware), spec.kind, spec.variant, spec.dtype, geometry,
        fa3_sparse_mla_roofline_operand_key(spec, hardware, None, method))
    peers = None
    if bucket in prices:
        first_spec, target, first_price, peers = prices[bucket]
        if first_spec is spec:
            memo._hit_count += multiplicity
            return first_price
        if peers is None:
            peers = {memo.contract_key(first_spec): first_price}
            prices[bucket] = first_spec, target, first_price, peers
        key = memo.contract_key(spec)
        if key in peers:
            memo._hit_count += multiplicity
            return peers[key]
    with prediction_memory_program_reuse(execution_cache=execution_specs):
        prediction = predict(spec, hardware, method)
    if not isinstance(prediction, KernelCost):
        raise TypeError("kernel_base.predict must return KernelCost")
    if peers is None:
        prices[bucket] = spec, hardware, prediction, None
    else:
        peers[key] = prediction
    memo._miss_count += 1
    memo._hit_count += multiplicity - 1
    return prediction


def _predict_current_plan(plan, hardware_by_id, method, memo, memory_backend, *, residency=None):
    if memory_backend is not None:
        return _predict_memory_plan(plan, hardware_by_id, method, memory_backend)
    from .attention_memory_bindings import _FA3SourceCallContext, fa3_plan_call_groups, predict_fa3_plan_call

    # Partition the current DAG once, using identical specs and ordered launch
    # recipes. The same binder handles plain calls, detached stages and changed
    # slots. Only unbound canonical plans can use its expansion map.
    ordered_calls = plan.topological_order()
    submissions = (ordered_unbound_submissions(plan)
        if residency is None and type(plan) is PhysicalKernelPlan and type(memo) is KernelCostMemo
        and _canonical_submission_order(hardware_by_id) else None)
    if submissions is None:
        rows = ((i, 1) for i in range(len(ordered_calls)))
        fa3_context = _FA3SourceCallContext(ordered_calls)
        fa3_groups = fa3_plan_call_groups(ordered_calls, source_context=fa3_context)
    else:
        rows, names, first = submissions
        fa3_groups = {}

    # These references have exactly this plan's lifetime. Each value also
    # appears in the output. The run-owned memo retains only structure.
    prices = {}
    if submissions is not None:
        execution_specs = memo._current_execution_specs(memory_prediction_source_epoch())

    # The lifetime of a price is exactly one invocation of this plan.
    invocation = object()
    replay_prices = {}
    if residency is not None:
        from astermind.engine.compute.uni3sim.src.kernel.cache_state import cache_access, dense_replay_key, repeat_accesses, split_k_ports
        from astermind.engine.compute.uni3sim.src.serving.workload.traced_forward import DeviceCachePorts
        device_cache, workload, namespaces = residency
        bypass = _BYPASS_REUSE.get()
        if memo is None:
            layout = DeviceCachePorts(0)
        else:
            if memo._cache_ports is None:
                memo._cache_ports = DeviceCachePorts(memo.max_entries)
            layout = memo._cache_ports
        bind_ports = layout.bind(workload, namespaces, invocation)
        ports = {}
        partials = {}
        replay_by_spec = {}

    def evaluate(spec, hardware, method, memory_bindings):
        if residency is not None and hardware.kernel_memory_model == "gpu_mshr":
            cache = device_cache((call.pool_name, call.rank), hardware)
            if cache.study is not None:
                cache.study.start_call(spec, hardware)
                price = evaluate_call(spec, hardware, method, memory_bindings, cache)
                return cache.study.finish_call(price)
            return evaluate_call(spec, hardware, method, memory_bindings, cache)
        return evaluate_call(spec, hardware, method, memory_bindings, None)

    def evaluate_call(spec, hardware, method, memory_bindings, cache):
        if cache is not None:
            node_id, = call.source_node_ids
            if spec is not call.kernel_spec:
                inputs = outputs = ()
            elif node_id in ports:
                inputs, outputs = ports[node_id]
            else:
                inputs, outputs = bind_ports(node_id, call.rank)
                ports[node_id] = inputs, outputs
            dense = spec.kind == KernelType.GEMM and spec.variant in ("gemm", "gemv")
            if dense and (len(inputs) != 2 or len(outputs) != 1):
                # No proven alias for this private submission.
                inputs, outputs = (object(), object()), (object(),)
            node = (invocation, node_id)
            if spec is call.kernel_spec and spec.variant in ("gemm", "gemm_reduce"):
                inputs, outputs = split_k_ports(
                    spec, inputs, outputs, partials, node, call.call_id, call.dependencies)
            cache.begin(node, flush=spec.l2_execution_context.cache_flushed_before_launch)
            current = cache, inputs, outputs
            # Only the first read can be discounted independently of
            # preceding evictions. A later resident operand requires
            # fresh pricing. Reapply all reads and writes on every call.
            replay = dense_replay_key(current) if dense else ()
            if cache.study is not None and cache.study.price_silu and spec.variant == "silu":
                # A prior price cannot prove this particular producer still resides.
                replay = None
            if bypass or memory_bindings is not None or cache.groups != 1 or replay is None:
                if memo is not None:
                    memo._miss_count += 1
                with cache_access(cache, node, inputs, outputs):
                    return _predict_with_memory(spec, hardware, method, memory_bindings)
            # Retain spec identities for this plan only. Distinct immutable
            # specs may share the table only after a full contract comparison.
            identity = id(spec), id(hardware)
            if identity not in replay_by_spec:
                contract = id(hardware), memo.contract_key(spec, bound=True)
                if contract not in replay_prices:
                    replay_prices[contract] = {}
                replay_by_spec[identity] = spec, replay_prices[contract]
            _, table = replay_by_spec[identity]
            key = len(inputs), len(outputs), replay
            if key in table:
                memo._hit_count += 1
                value, events = table[key]
                repeat_accesses(events, current)
                return value
            with cache_access(cache, node, inputs, outputs):
                with prediction_memory_program_reuse(execution_cache=memo._current_execution_specs(
                        memory_prediction_source_epoch())):
                    value = _predict_with_memory(spec, hardware, method, memory_bindings)
                memo._miss_count += 1
                # Non-matrix programs contribute pressure only. Never share
                # one whose nested submissions priced an operand raster.
                if dense or not cache.replayed:
                    table[key] = value, tuple(cache.events)
                return value
        if memo is None:
            return _predict_with_memory(spec, hardware, method, memory_bindings)
        if submissions is None:
            return memo.predict(spec, hardware, method, memory_bindings=memory_bindings,
                                equivalent_call_count=multiplicity)
        if memory_bindings is not None:
            raise ValueError("an unbound submission cannot acquire explicit memory bindings")
        return _price_unbound(spec, hardware, method, memo, prices, execution_specs, multiplicity)

    predictions = {}
    check_concurrency = False
    for position, multiplicity in rows:
        call = ordered_calls[position]
        hardware = hardware_for_call(call, hardware_by_id)
        if call.call_id in fa3_groups:
            predictions[call.call_id] = _price_call(plan, position, call.call_id, predict_fa3_plan_call,
                call, fa3_groups[call.call_id], hardware, method, evaluate, source_calls=fa3_context)
            continue
        if _bound_fp8_source_call(call):
            if _logical_v3_experts(call, method):
                predictions[call.call_id] = _price_call(plan, position, call.call_id, evaluate,
                    call.kernel_spec, hardware, method, memory_bindings=None)
                continue
            predictions[call.call_id] = _price_call(plan, position, call.call_id, _predict_bound_fp8_source_call,
                call, lambda spec: evaluate(spec, hardware, method, memory_bindings=None))
            # A representative shares its exact spec and hardware with every
            # occurrence. Only build the full dependency index if an eligible
            # submission exists. Actual overlap still depends on each join.
            if method == "two_step" and not check_concurrency:
                check_concurrency = memo is None or _concurrent_w1_eligible(call.kernel_spec, hardware)
            continue
        sidecar = _source_sidecar_specs(call, hardware,
            recipes=memo.stage_recipes if type(memo) is KernelCostMemo else None)
        if sidecar is not None:
            predictions[call.call_id] = _price_call(plan, position, call.call_id, _price_sidecar,
                call, sidecar, method, lambda child: evaluate(child, hardware, method,
                    memory_bindings=call.memory_bindings if child is call.kernel_spec else None))
            continue
        predictions[call.call_id] = _price_call(plan, position, call.call_id, evaluate,
            call.kernel_spec, hardware, method, memory_bindings=call.memory_bindings)
    if submissions is not None and len(predictions) < len(names):
        predictions = dict(zip(names, map(predictions.__getitem__, first), strict=True))
    if check_concurrency:
        multiplicity = 1
        # Repricing the overlap does not submit another memory access.
        _price_glm_concurrent_w1(ordered_calls, predictions, hardware_by_id,
            _predict_with_memory if residency is not None else evaluate)
    return predictions


class _MemoryLifetimes:
    """Native last-consumer accounting, independent of storage timestamps."""

    def __init__(self):
        self.call_objects = {}
        self.uses = {}
        self.retire = set()

    def finish_call(self, identity, backend):
        releases = []
        for key, (allocation, kind) in self.call_objects[identity].items():
            self.uses[key] -= 1
            if self.uses[key] == 0 and key in self.retire:
                releases.append((*key, allocation, kind))
        backend.release_objects(identity, tuple(releases))


def _external_gap(call, method, condition):
    spec = call.kernel_spec
    implementation = identify_kernel(spec).implementation
    return Unsupported(spec.kind, spec.variant, spec.hardware_id, method,
        "external_memory", condition, dtype=spec.dtype, shape=spec.shape,
        implementation=None if implementation is None else implementation.identity,
        location=call.call_id, deployment=prediction_conditions(spec))


def _check_external_call(call, hardware, method, fa3_groups, block_repeats):
    """Apply the native binding gate and the external plan's static requirements."""
    if call.call_id in fa3_groups:
        raise _external_gap(call, method, "HBFrame Serving does not support grouped FA3 source calls")
    if _bound_fp8_source_call(call):
        raise _external_gap(call, method, "HBFrame Serving does not support grouped FP8 expert calls")
    sidecar = _source_sidecar_specs(call, hardware)
    if sidecar is not None:
        for role, launch, child in sidecar:
            if child is None:
                raise _sidecar_gap(call, method, role, launch)
        if len(sidecar) != 1 or sidecar[0][2] is not call.kernel_spec:
            raise _external_gap(call, method, "attached physical launches require stage-local memory bindings")
    require_binding(identify_kernel(call.kernel_spec, hardware), hardware, method, location=call.call_id)
    if block_repeats:
        raise _external_gap(call, method, "external memory requires materialized source calls")
    if call.kernel_spec.kind is KernelType.KV_OFFLOAD:
        raise _external_gap(call, method, "Host offload is outside the HBFrame integration")
    if call.memory_bindings is None:
        raise _external_gap(call, method, call.memory_unbound_reason or "source memory bindings are missing")
    if call.kernel_spec.kind is not KernelType.COMMUNICATION and hardware.kernel_memory_model != "gpu_mshr":
        raise _external_gap(call, method, "external completion composition requires GPU memory paths")


def _prepare_external_call(call, hardware, method, backend, fa3_groups, block_repeats):
    from astermind.engine.compute.uni3sim.src.kernel.kernel_base import build_memory_access_program
    from astermind.engine.compute.uni3sim.src.kernel.memory_access import Granularity
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import MemoryInvocation

    _check_external_call(call, hardware, method, fa3_groups, block_repeats)
    if isinstance(call.memory_bindings, MemoryInvocation):
        call = replace(call, memory_bindings=call.memory_bindings.materialized)
    program = build_memory_access_program(call.kernel_spec, hardware, call.memory_bindings,
        Granularity.KERNEL, program_id=call.call_id)
    if not program.coverage.executable:
        raise _external_gap(call, method, "source memory program is not executable")
    tasks = (backend.communication_tasks(call, program)
        if call.kernel_spec.kind is KernelType.COMMUNICATION else ())
    return call, program, tasks


def _price_external_call(call, hardware, method, backend, program, tasks):
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import ElementwiseBindings
    from astermind.engine.compute.uni3sim.src.kernel.memory_backend import MemoryExecutionContext

    if call.kernel_spec.kind is KernelType.COMMUNICATION:
        prepare, commit = tasks
        backend.apply_state(prepare, backend.time_ps)
        value = predict(call.kernel_spec, hardware, method, location=call.call_id)
        backend.apply_state(commit, backend.time_ps)
        return value

    binding = call.memory_bindings
    context = MemoryExecutionContext(None, program.program_id, program.binding_id,
        call.call_id, program=program, compute=method, memory_backend=backend,
        source_memory=call.memory_source, rank_id=call.rank, access_bindings=binding)
    pricing = None if (method == "operator_roofline" or isinstance(binding, ElementwiseBindings)
        and binding.logical_regions) else binding
    return predict(call.kernel_spec, hardware, method, location=call.call_id,
        memory_bindings=pricing, memory_context=context)


def _predict_memory_plan(plan, hardware_by_id, method, backend):
    """Price every materialized call against its current storage state."""
    from astermind.engine.compute.uni3sim.src.kernel.memory_access import EventKind
    from .attention_memory_bindings import fa3_plan_call_groups

    calls = tuple(plan.topological_order())
    fa3_groups = fa3_plan_call_groups(calls)
    lifetime = _MemoryLifetimes()
    prepared = []
    failure = None
    values = {}
    for call in calls:
        hardware = hardware_for_call(call, hardware_by_id)
        try:
            bound, program, tasks = _prepare_external_call(
                call, hardware, method, backend, fa3_groups, plan.block_repeats)
            source = call.memory_source
            objects = backend.consumer_objects(program, source, call.rank, tasks)
        except Unsupported as error:
            failure = error
            break
        except NotImplementedError as error:
            failure = _external_gap(call, method, str(error))
            break
        persistent = dict(source.persistent_allocations)
        source_ids = {allocation.allocation_id for allocation in source.allocations}
        retiring = ({allocation.allocation_id for allocation in source.allocations
            if allocation.freed_event is not None} - persistent.keys())
        retiring.update(event.allocation_id for event in program.events if event.kind is EventKind.FREED)
        retiring.update(allocation.allocation_id for allocation in program.allocations
            if allocation.allocation_id not in source_ids)
        for key in objects:
            lifetime.uses[key] = lifetime.uses[key] + 1 if key in lifetime.uses else 1
            if objects[key][0].allocation_id in retiring:
                lifetime.retire.add(key)
        lifetime.call_objects[call.call_id] = objects
        prepared.append((bound, hardware, program, tasks))

    if prepared:
        backend.initialize_sources(tuple(call.memory_source for call, _, _, _ in prepared),
            tuple(program for _, _, program, _ in prepared))
        events = backend.serving_events
        if events is not None:
            events.prepare_kernels(tuple(call for call, _, _, _ in prepared))
        backend.begin_step()
        try:
            for call, hardware, program, tasks in prepared:
                if events is not None:
                    events.enter_kernel(call)
                value = _price_call(plan, len(values), call.call_id, _price_external_call,
                    call, hardware, method, backend, program, tasks)
                values[call.call_id] = value if events is None else events.finish_kernel(value)
                lifetime.finish_call(call.call_id, backend)
            if failure is not None:
                raise _plan_failure(plan, len(values), failure.location, failure) from failure
        except BaseException:
            backend.abort_step()
            raise
        else:
            backend.end_step()
    elif failure is not None:
        raise _plan_failure(plan, len(values), failure.location, failure) from failure
    return values
