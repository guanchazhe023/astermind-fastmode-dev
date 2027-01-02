"""Pure production predictor interface and one-to-one kind registry."""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from functools import lru_cache
from importlib import import_module
from typing import Dict, Mapping, Optional, Tuple, Type

from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import (
    KernelType, KernelCost, KernelSpec,
    graph_replayed_launch, prediction_from_ns,
)
from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionInput
from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import (
    COMPUTE_MODELS, implementation_method,
    KernelRequest, CostModelBinding, Unsupported, identify_kernel, prediction_conditions,
    require_binding, require_request_compute, resolve_kernel, logical_dense_request, logical_dense_prediction,
)


class KernelPredictor(ABC):
    kind: KernelType

    @abstractmethod
    def two_step(self, kernel: KernelSpec, hardware) -> KernelCost:
        ...

    @abstractmethod
    def operator_roofline(self, kernel: KernelSpec, hardware) -> KernelCost:
        ...

    def resource_input(self, kernel: KernelSpec, hardware):
        """Return the analytical resource input and compulsory traffic.

        Compute predictors expose this for Oracle observation normalization and
        ablation. Transfer predictors may leave it unsupported.
        """
        raise NotImplementedError(f"resource input is not available for {self.kind.value}")

    def roofline_without_launch(self, kernel: KernelSpec, hardware) -> KernelCost:
        """Price proven logical work without asserting execution support.

        Owners must explicitly implement this for a closed source contract.
        The default preserves the unsupported boundary for every other kind
        and variant; no launch, occupancy or compiler services are inferred.
        """
        raise NotImplementedError(
            f"{kernel.kind.value}/{kernel.variant} unsupported: {kernel.unsupported_reason}")

    def analytical_without_launch(self, kernel: KernelSpec, hardware) -> KernelCost:
        """Price an explicitly modeled analytical helper in a Forward run.

        A missing native launch is independent of a known performance model.
        Owners must define the supported analytical work; the default rejects
        unknown work rather than silently omitting it or inventing a launch.
        """
        raise NotImplementedError(
            f"{kernel.kind.value}/{kernel.variant} unsupported: {kernel.unsupported_reason}")

    def forward_resource_input(self, kernel: KernelSpec, hardware):
        """Return the analytical input consumed by the Forward path.

        Most predictors Forward the public source-contract representation.
        A predictor may override this only when Forward uses an equivalent,
        compact representation that is intentionally distinct for contract
        inspection.
        """
        return self.resource_input(kernel, hardware)

    def oracle_resource_input(self, kernel: KernelSpec, hardware):
        """Return the resource input consumed by Oracle normalization.

        Most predictors use their public source-contract representation.
        Predictors with an exactly equivalent compact analytical envelope may
        override this without changing the public ``resource_input`` route.
        """
        return self.resource_input(kernel, hardware)

    def oracle(self, kernel: KernelSpec, hardware, oracle_input) -> KernelCost:
        """Price an observation-normalized resource input with this predictor."""
        from astermind.engine.compute.uni3sim.src.kernel.formula import PerformanceFormula

        if not isinstance(oracle_input, PredictionInput):
            raise TypeError(
                "oracle requires an observation-normalized PredictionInput, "
                f"got {type(oracle_input).__name__}")
        return PerformanceFormula(hardware).predict_kernel(oracle_input)

    def pipeweave(self, kernel: KernelSpec, hardware,
                  *, model_hardware: Optional[str] = None) -> KernelCost:
        del model_hardware
        raise NotImplementedError(f"PipeWeave does not support {self.kind.value}")

    def predict(self, kernel: KernelSpec, hardware,
                compute: str = "two_step", *, oracle_input=None,
                model_hardware: Optional[str] = None) -> KernelCost:
        """Predict a KernelSpec using the requested mode's dispatch."""
        if not isinstance(kernel, KernelSpec):
            raise TypeError(f"predict requires KernelSpec, got {type(kernel).__name__}")
        if kernel.kind is not self.kind:
            raise ValueError(f"{type(self).__name__} cannot predict {kernel.kind.value}")
        hardware_id = hardware.hardware_id
        if kernel.hardware_id != hardware_id:
            raise ValueError(
                f"KernelSpec hardware_id={kernel.hardware_id} does not match HWSpec {hardware_id}")
        if compute in COMPUTE_MODELS:
            return predict(kernel, hardware, compute, oracle_input=oracle_input, model_hardware=model_hardware)
        return self._execute_prediction(kernel, hardware, compute, binding=None,
            oracle_input=oracle_input, model_hardware=model_hardware)

    def _execute_prediction(self, kernel: KernelSpec, hardware, method: str, *,
                            binding: CostModelBinding | None, oracle_input=None,
                            model_hardware: Optional[str] = None) -> KernelCost:
        """Execute an internally resolved binding or an evaluation mode."""
        from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
        if binding is not None:
            return getattr(self, binding.entrypoint)(kernel, hardware)
        if isinstance(hardware, HWSpec) and hardware.roofline_only:
            raise NotImplementedError("aggregate hardware profile supports operator_roofline only; native execution services are unknown")
        if kernel.execution_support == "unsupported":
            raise NotImplementedError(
                f"{kernel.kind.value}/{kernel.variant} unsupported: "
                f"{kernel.unsupported_reason}")
        if kernel.execution_support != "supported":
            raise AssertionError(
                f"unhandled KernelSpec execution support: "
                f"{kernel.execution_support!r}")
        if method == "oracle":
            if model_hardware is not None:
                raise ValueError("model_hardware is only valid for PipeWeave")
            return self.oracle(kernel, hardware, oracle_input)
        elif method == "roofline_span_floor":
            if oracle_input is not None:
                raise ValueError("oracle_input is only valid for the Oracle method")
            if model_hardware is not None:
                raise ValueError("model_hardware is only valid for PipeWeave")
            return self._roofline_span_floor(kernel, hardware)
        elif method == "pipeweave":
            if oracle_input is not None:
                raise ValueError("oracle_input is only valid for the Oracle method")
            return self.pipeweave(
                kernel, hardware, model_hardware=model_hardware)
        else:
            raise ValueError(f"unknown compute model: {method!r}")


    def _roofline_span_floor(self, kernel: KernelSpec, hardware) -> KernelCost:
        """Roofline bounded below by the card's measured launch span floor.

        Roofline prices only aggregate demand, so a launch whose demand is
        tiny costs almost nothing, while an independent microbenchmark shows
        that any memory-touching launch spans at least the published
        ``small_kernel_span_floor``.  This method keeps Roofline unchanged as
        a baseline and composes that measured floor by maximum; transfers
        carry no GPU launch and keep their Roofline price.
        """
        from astermind.engine.compute.uni3sim.src.kernel.formula import small_kernel_span_floor_s

        prediction = self.operator_roofline(kernel, hardware)
        if kernel.transfer is not None:
            return prediction
        floor_s = small_kernel_span_floor_s(
            hardware, kernel.launch.grid_size, kernel.variant,
            graph_replayed_launch(kernel))
        if prediction.t_total_s >= floor_s:
            return prediction
        return prediction_from_ns(floor_s * 1e9, "launch_span_floor")


_REGISTRY: Dict[KernelType, Tuple[str, str]] = {
    KernelType.GEMM: ("gemm", "GEMMPredictor"),
    KernelType.FLASH_ATTN: ("flash_attn", "FlashAttentionPredictor"),
    KernelType.EAGER_ATTN: ("eager_attn", "EagerAttentionPredictor"),
    KernelType.SPARSE_ATTN_INDEXER: (
        "sparse_attn_indexer", "SparseAttentionIndexerPredictor"),
    KernelType.SPARSE_ATTN: ("sparse_attn", "SparseAttentionPredictor"),
    KernelType.KV_CACHE: (
        "kv_cache_update", "KVCacheUpdatePredictor"),
    KernelType.FUSED_MOE: ("fused_moe", "FusedMoEPredictor"),
    KernelType.UNFUSED_MOE: ("unfused_moe", "UnfusedMoEPredictor"),
    KernelType.VECTOR: ("vector", "VectorPredictor"),
    KernelType.COMMUNICATION: ("communication", "CommunicationPredictor"),
    KernelType.MEMCPY: ("memcpy", "MemcpyPredictor"),
    KernelType.KV_OFFLOAD: ("kv_offload", "KVOffloadPredictor"),
}


def create_predictor(kernel_type: KernelType | str) -> KernelPredictor:
    kind = KernelType.parse(kernel_type)
    module_name, class_name = _REGISTRY[kind]
    # Use the same import operation as a local "from module import class".
    # This still resolves a replaced registry or class on every prediction.
    module = __import__(f"astermind.engine.compute.uni3sim.src.kernel.predictors.{module_name}", fromlist=(class_name,))
    cls: Type[KernelPredictor] = getattr(module, class_name)
    predictor = cls()
    if predictor.kind is not kind:
        raise RuntimeError(f"registry mismatch for {kind.value}: {type(predictor).__name__}")
    return predictor


_COMPUTE_MODEL = ContextVar("compute_model", default="two_step")
# Only installed during an AsterMind reference step. Standalone predictions stay strict.
unbound_gather_cost = ContextVar("unbound_gather_cost", default=None)
_PLAIN_GATHER_FIELDS = frozenset(("gather_factor", "index_count", "index_bytes",
                                  "scattered", "materialized_output"))


@contextmanager
def compute_scope(compute):
    """Nested physical calls inherit the cost model of their enclosing plan."""
    token = _COMPUTE_MODEL.set(compute)
    try:
        yield
    except Unsupported as error:
        if compute == "impl_aware_roofline" and error.compute == "two_step":
            raise error.at(error.location, compute=compute) from error
        raise
    finally:
        _COMPUTE_MODEL.reset(token)


def predict(kernel_spec: KernelSpec | KernelRequest, hardware,
            compute: str = "two_step", *, oracle_input=None,
            model_hardware: Optional[str] = None,
            memory_context=None, memory_bindings=None, location=None, cache_state=None, cache_policy="B",
            projected_traffic=None) -> KernelCost:
    """Price one kernel from semantics or a normalized observation.

    projected_traffic is an experimental fixed-call Impl-Aware Roofline
    calculation on a static projection. It never resolves a launch.
    "launch_ingress" uses both memory ports and the task floor, with
    launch-bound operand counts for grouped GPU matrix calls only.
    """
    if projected_traffic is not None:
        if (compute != "impl_aware_roofline" or not isinstance(kernel_spec, KernelSpec)
                or cache_policy != "B" or any(value is not None for value in (
                    oracle_input, model_hardware, memory_context, memory_bindings, cache_state))):
            raise ValueError("projected traffic requires an isolated impl_aware_roofline KernelSpec")
        from astermind.engine.compute.uni3sim.src.kernel.predictors.projected_peak import projected_peak
        return projected_peak(kernel_spec, hardware, projected_traffic)
    if compute == "impl_aware_roofline":
        with compute_scope(compute):
            return predict(kernel_spec, hardware, implementation_method(compute),
                oracle_input=oracle_input, model_hardware=model_hardware,
                memory_context=memory_context, memory_bindings=memory_bindings, location=location,
                cache_state=cache_state, cache_policy=cache_policy)
    method = compute
    if isinstance(kernel_spec, KernelRequest):
        require_request_compute(kernel_spec, hardware, method, location=location)
    if cache_state is not None:
        from astermind.engine.compute.uni3sim.src.kernel.cache_state import DeviceLRU, cache_access
        if cache_state not in ("cold", "warm") or method != "two_step" or memory_context is not None:
            raise ValueError("cold/warm cache replay requires implementation-aware service")
        if kernel_spec.kind is not KernelType.GEMM or kernel_spec.variant not in ("gemm", "gemv"):
            raise NotImplementedError("standalone cache replay requires dense matrix operands")
        if (isinstance(kernel_spec, KernelSpec) and cache_state == "warm"
                and kernel_spec.l2_execution_context.cache_flushed_before_launch):
            raise ValueError("a flushed launch cannot inherit a warm cache")
        cache = DeviceLRU(int(hardware.l2_replacement_capacity_bytes), cache_policy)
        for invocation in range(2 if cache_state == "warm" else 1):
            with cache_access(cache, invocation, ("A", "B"), ("C",)):
                result = predict(kernel_spec, hardware, method, oracle_input=oracle_input,
                    model_hardware=model_hardware, memory_bindings=memory_bindings, location=location)
            if not cache.replayed:
                raise NotImplementedError("no operand replay for this matrix implementation")
        return result
    if cache_policy != "B":
        raise ValueError("cache_policy requires cold or warm cache_state")
    # Nested physical calls inherit the requested pricing model, including
    # its parameter checks. Implementation selection remains shared.
    pricing = ("impl_aware_roofline"
               if method == "two_step" and _COMPUTE_MODEL.get() == "impl_aware_roofline" else method)
    if pricing == "impl_aware_roofline" and memory_context is not None:
        raise ValueError("impl_aware_roofline cannot consume timed external memory service")
    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
    if (isinstance(hardware, HWSpec) and hardware.measured_bandwidth_reference
            and (method != "operator_roofline" or not isinstance(kernel_spec, KernelSpec)
                 or memory_context is not None)):
        raise ValueError("the measured bandwidth reference is an isolated KernelSpec comparison only")
    if method == "operator_roofline" and isinstance(hardware, HWSpec) and memory_context is None:
        hardware = hardware.rated_bandwidth_view()
    if memory_context is not None and not isinstance(kernel_spec, KernelRequest):
        _validate_memory_context(memory_context, kernel_spec, hardware, method)
    if method in ("two_step", "operator_roofline"):
        if oracle_input is not None:
            raise ValueError("oracle_input is only valid for the Oracle method")
        if model_hardware is not None:
            raise ValueError("model_hardware is only valid for PipeWeave")
    binding = None
    if isinstance(kernel_spec, KernelRequest):
        if method not in ("two_step", "operator_roofline"):
            raise ValueError(f"semantic kernel requests do not support {method!r}")
        request = kernel_spec
        if method == "operator_roofline" and logical_dense_request(request, hardware) and memory_context is None:
            if memory_bindings is not None:
                raise ValueError("logical dense Roofline cannot consume explicit memory_bindings")
            _, prediction = logical_dense_prediction(request, hardware, location=location)
            return prediction
        try:
            selection = resolve_kernel(request, hardware, location=location)
        except Unsupported as error:
            raise error.at(location, compute=method) from error
        if not selection.calls:
            if memory_context is not None or memory_bindings is not None:
                raise ValueError("a proven copy alias cannot carry execution memory bindings")
            return prediction_from_ns(0.0, "alias")
        if len(selection.calls) > 1:
            from astermind.engine.compute.uni3sim.src.kernel.cache_state import request_stage
            if memory_context is not None or memory_bindings is not None:
                raise ValueError("multi-launch requests require stage-local memory bindings")
            predictions = []
            partials = {}
            for index, selected in enumerate(selection.calls):
                stage = f"{location or 'kernel'}/{index}"
                try:
                    binding = require_binding(selected, hardware, pricing, location=stage, deployment=request.deployment)
                    with request_stage(selected.spec, partials, index, selection.dependencies[index]):
                        predictions.append(_predict_bound_spec(
                            selected.spec, hardware, method, binding=binding, location=stage))
                except Unsupported as error:
                    progress = {"completed": index, "unchecked": len(selection.calls) - index - 1}
                    if error.plan_progress is not None:
                        progress["source_stages"] = error.plan_progress
                    failure_location = stage if error.location is None else error.location
                    raise error.at(failure_location, plan_progress=progress) from error
            return _serial_kernel_cost(predictions)
        selected, = selection.calls
        if memory_context is not None:
            _validate_memory_context(memory_context, selected.spec, hardware, method)
        binding = require_binding(selected, hardware, pricing, location=location, deployment=request.deployment)
        kernel_spec = selected.spec
    elif not isinstance(kernel_spec, KernelSpec):
        raise TypeError("predict requires KernelRequest or KernelSpec")
    elif method in ("two_step", "operator_roofline"):
        if kernel_spec.hardware_id != hardware.hardware_id:
            raise ValueError(
                f"KernelSpec hardware_id={kernel_spec.hardware_id} does not match HWSpec {hardware.hardware_id}")
        selected = identify_kernel(kernel_spec, hardware)
        try:
            binding = require_binding(selected, hardware, pricing, location=location)
        except Unsupported as error:
            fallback = unbound_gather_cost.get()
            if (fallback is None or method != "two_step"
                    or error.category != "implementation_undetermined" or error.implementation is not None
                    or kernel_spec.kind is not KernelType.VECTOR or kernel_spec.variant != "gather"
                    or kernel_spec.launch is not None or not kernel_spec.attributes["materialized_output"]
                    # Exclude source-specific programs, e.g. embeddings and host Engram.
                    or kernel_spec.attributes.keys() != _PLAIN_GATHER_FIELDS
                    or memory_context is not None or memory_bindings is not None):
                raise
            return fallback(kernel_spec)
    value = _predict_bound_spec(kernel_spec, hardware, method, binding=binding,
        oracle_input=oracle_input, model_hardware=model_hardware,
        memory_bindings=memory_bindings, memory_context=memory_context, location=location)
    if method == "operator_roofline" and isinstance(hardware, HWSpec) and hardware.measured_bandwidth_reference:
        from dataclasses import replace
        from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionDiagnostics
        note = hardware.bandwidth_reference_conditions()
        info = value.diagnostics
        if info is None:
            info = PredictionDiagnostics(compute_time_s={}, memory=(), memory_access_classes=(),
                memory_arbitration=(), pipeline=None, critical_path=(), support_level="partial", limitations=note)
        else:
            info = replace(info, limitations=(*info.limitations, *note), support_level="partial")
        return replace(value, diagnostics=info)
    return value


def _serial_kernel_cost(predictions):
    resources = {}
    stages = {}
    for index, prediction in enumerate(predictions):
        stages[f"stage/{index}"] = prediction.t_total_s
        for role, seconds in prediction.t_per_resource.items():
            resources[role] = (resources[role] if role in resources else 0.0) + seconds
    return KernelCost(t_total_s=sum(stages.values()), t_per_group=stages,
        t_launch_s=sum(prediction.t_launch_s for prediction in predictions),
        bottleneck_group=max(stages, key=stages.__getitem__), t_per_resource=resources)


def _validate_memory_context(memory_context, kernel_spec, hardware, method):
    from astermind.engine.compute.uni3sim.src.kernel.memory_backend import MemoryExecutionContext

    if not isinstance(memory_context, MemoryExecutionContext):
        raise TypeError("memory_context requires MemoryExecutionContext")
    if memory_context.completion is not None:
        raise ValueError("external memory predictions require fresh service from the backend for this call")
    memory_context.validate(kernel_spec, hardware, method)


@lru_cache(maxsize=1)
def _prediction_scope_modules():
    # Keep imports lazy. Resolve the current hooks and context variables
    # from their owners on every submission, including nested predictions.
    from astermind.engine.compute.uni3sim.src.kernel import memory_access_builder, memory_backend, prediction_cache
    return memory_access_builder, memory_backend, prediction_cache


def _prediction_scope(kernel_spec, hardware, method, memory_bindings, memory_context):
    """An existing analytical plan already owns both input caches.

    Children still need a fresh binding invocation. Nested external services
    and public observers also require their own isolation and teardown.
    """
    memory, backend, cache = _prediction_scope_modules()
    if (memory_context is None and backend._PREDICTION_MEMORY_CONTEXT.get() is None
            and cache._RUNTIME_CACHES.get() is not None and memory._PREDICTION_MEMORY_PROGRAMS in copy_context()
            and not cache.public_resource_input_observation_active()):
        return memory.prediction_memory_bindings(kernel_spec, memory_bindings, method)
    return _isolated_prediction_scope(kernel_spec, hardware, method, memory_bindings, memory_context)


@contextmanager
def _isolated_prediction_scope(kernel_spec, hardware, method, memory_bindings, memory_context):
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import (
        prediction_memory_bindings, prediction_memory_input_scope,
    )
    from astermind.engine.compute.uni3sim.src.kernel.prediction_cache import (
        prediction_cache_scope, _public_resource_input_producer,
    )
    from astermind.engine.compute.uni3sim.src.kernel.memory_backend import prediction_memory_context
    with (prediction_cache_scope(reuse=memory_context is None),
            prediction_memory_context(memory_context), prediction_memory_input_scope(),
            prediction_memory_bindings(kernel_spec, memory_bindings, method),
            _public_resource_input_producer(kernel_spec, hardware, method)):
        yield


def _predict_bound_spec(kernel_spec, hardware, method, *, binding,
                        oracle_input=None, model_hardware=None,
                        memory_bindings=None, memory_context=None, location=None):
    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import MissingRatedBandwidth
    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import MissingHardwareParameter
    if kernel_spec.hardware_id != hardware.hardware_id:
        raise ValueError(
            f"KernelSpec hardware_id={kernel_spec.hardware_id} does not match HWSpec {hardware.hardware_id}")
    if binding is not None and binding.needs_rated_dram_check(hardware, _COMPUTE_MODEL.get()):
        # A cache-resident program may never request an external byte.
        # Reject the missing rate only when the selected work consumes it.
        hardware = hardware.rated_bandwidth_view()
    if kernel_spec.l2_execution_context.cache_flushed_before_launch:
        # A caller can replay a concrete launch or a multi-stage request
        # without a Serving plan. Respect its explicit flush in either case.
        from astermind.engine.compute.uni3sim.src.kernel.cache_state import active_cache
        current = active_cache()
        if current is not None:
            cache = current[0]
            cache.begin(cache.node, flush=True)
    if memory_context is not None and memory_context.memory_backend is not None:
        from dataclasses import replace
        memory_context = replace(memory_context, kernel=kernel_spec, hardware=hardware,
            access_bindings=memory_context.access_bindings
                if memory_context.access_bindings is not None else memory_bindings)
    with _prediction_scope(kernel_spec, hardware, method, memory_bindings, memory_context):
        predictor = create_predictor(kernel_spec.kind)
        try:
            if (method == "two_step" and _COMPUTE_MODEL.get() == "impl_aware_roofline"
                    and binding.entrypoint == "analytical_without_launch" and kernel_spec.kind is KernelType.VECTOR):
                value = predictor.roofline_without_launch(kernel_spec, hardware)
            else:
                value = predictor._execute_prediction(kernel_spec, hardware, method, binding=binding,
                    oracle_input=oracle_input, model_hardware=model_hardware)
            if memory_context is not None:
                from astermind.engine.compute.uni3sim.src.kernel.memory_backend import require_cost_memory_service
                memory_context = require_cost_memory_service()
        except MissingRatedBandwidth as error:
            raise MissingHardwareParameter(kernel_spec.kind, kernel_spec.variant, kernel_spec.hardware_id,
                method, "hardware_parameter_missing", str(error), dtype=kernel_spec.dtype,
                shape=kernel_spec.shape, location=location, deployment=prediction_conditions(kernel_spec)) from error
        except Unsupported:
            raise
        except NotImplementedError as error:
            if method not in ("two_step", "operator_roofline"):
                raise
            selected = identify_kernel(kernel_spec)
            identity = None if selected.implementation is None else selected.implementation.identity
            raise Unsupported(kernel_spec.kind, kernel_spec.variant, kernel_spec.hardware_id,
                method, "model_condition", str(error), dtype=kernel_spec.dtype,
                shape=kernel_spec.shape, implementation=identity, location=location,
                deployment=prediction_conditions(kernel_spec)) from error
    if memory_context is not None and memory_context.completion is not None:
        from dataclasses import replace
        completion = memory_context.completion
        if not completion.path_services:
            # Roofline/closed-form helpers may price several internal stages.
            # Replace their aggregate memory component once, without using
            # the memory DAG's makespan or its absolute completion timestamp.
            memory_s = max(completion.resource_time_s, completion.first_response_s)
            execution_s = value.t_total_s - value.t_launch_s
            total = value.t_launch_s + memory_s if memory_s > execution_s else value.t_total_s
            dispatched = value.dispatched_roofline_s
            value = replace(value, t_total_s=total,
                dispatched_roofline_s=None if dispatched is None else max(dispatched, total),
                bottleneck_group="external_memory_service" if memory_s > execution_s else value.bottleneck_group,
                t_per_group={**value.t_per_group, "external_memory_service": memory_s},
                t_per_resource={**value.t_per_resource, "external_memory_service": completion.resource_time_s})
    if (memory_context is not None and memory_context.completion is not None
            and value.diagnostics is not None):
        from dataclasses import replace
        value = replace(value, diagnostics=replace(value.diagnostics,
            support_level="partial", limitations=tuple(dict.fromkeys((
                *value.diagnostics.limitations,
                *memory_context.completion.limitations,
                "statistical external memory service; per-tile compute/memory interaction is future work")))))
    if kernel_spec.transfer is not None and kernel_spec.transfer.io_resources:
        from astermind.engine.compute.uni3sim.src.kernel.predictors.communication import streaming_io_prediction
        value = streaming_io_prediction(kernel_spec.transfer, value, hardware)
    return value


def registered_kernel_types():
    return frozenset(_REGISTRY)


# Families whose prediction depends on part of the KernelSpec only through a
# coarser physical class.  A family listed here exports
# ``prediction_equivalence_attributes``; every other family is identified by
# its exact contract.
_EQUIVALENCE_FAMILIES = frozenset((KernelType.FUSED_MOE, KernelType.VECTOR))
_EQUIVALENCE_DECLARATIONS: Dict[KernelType, object] = {}


def prediction_equivalence_attributes(kernel_spec: KernelSpec):
    """Return the canonical attributes naming this launch's physical class.

    A predictor that reads a contract field only through reductions coarser
    than the field itself can declare the canonical member of that class, so
    a run-local memo reuses one prediction across every launch the hardware
    cannot tell apart.  ``None`` means the exact contract is the class.
    """

    if not isinstance(kernel_spec, KernelSpec):
        raise TypeError(
            "prediction equivalence requires KernelSpec, got "
            f"{type(kernel_spec).__name__}")
    kind = kernel_spec.kind
    if kernel_spec.source_launches is not None or kind not in _EQUIVALENCE_FAMILIES:
        return None
    if kind in _EQUIVALENCE_DECLARATIONS:
        declaration = _EQUIVALENCE_DECLARATIONS[kind]
    else:
        module_name, _class_name = _REGISTRY[kind]
        module = import_module(f"astermind.engine.compute.uni3sim.src.kernel.predictors.{module_name}")
        declaration = module.prediction_equivalence_attributes
        _EQUIVALENCE_DECLARATIONS[kind] = declaration
    attributes = declaration(kernel_spec)
    if attributes is None:
        return None
    if not isinstance(attributes, Mapping):
        raise TypeError(
            "prediction equivalence attributes must be a mapping")
    return attributes


def prediction_equivalence_fields(kernel_spec: KernelSpec):
    """Return field substitutions naming a predictor's exact physical class.

    These values are used only as memo keys. The actual KernelSpec, graph,
    launch, and prediction remain unchanged. Families without a declaration
    retain their complete contract as their key.
    """

    attributes = prediction_equivalence_attributes(kernel_spec)
    if kernel_spec.source_launches is None and kernel_spec.kind is KernelType.FLASH_ATTN:
        module = import_module("astermind.engine.compute.uni3sim.src.kernel.predictors.flash_attn")
        return module.prediction_equivalence_fields(kernel_spec)
    if attributes is not None:
        return {"attributes": attributes}
    return None


def build_memory_access_program(kernel_spec, hardware, bindings, granularity,
                                *, program_id: str, tile=None):
    """Build untimed logical access work through the kernel owner."""
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import build_memory_access_program as build
    return build(kernel_spec, hardware, bindings, granularity,
                 program_id=program_id, tile=tile)
