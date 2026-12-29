"""Use the pinned SysPrism forward in Fast, retaining AsterMind's scheduler and ISL clock."""
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from importlib import import_module
from pathlib import Path

from .cell_compute import TimedCall, TimedPlan, timeline_intervals
from .sysprism import COMMIT


_ROOT = Path(__file__).parent / "sysprism"


def _unsupported_reason(exc):
    if isinstance(exc, FileNotFoundError):
        # Missing optional evidence must not turn into a fabricated prediction.
        if not exc.filename or not Path(exc.filename).resolve().is_relative_to(_ROOT.resolve()):
            raise exc
        return "missing dev reference " + Path(exc.filename).name
    return (getattr(exc, "condition", None) or str(exc) or type(exc).__name__)[:360]


def _port(value):
    """Reconstruct typed scheduler inputs in the isolated dev namespace."""
    if isinstance(value, tuple):
        return tuple(map(_port, value))
    cls = type(value)
    if not cls.__module__.startswith("src."):
        return value
    destination = __package__ + ".sysprism." + cls.__module__
    try:
        module = import_module(destination)
    except ModuleNotFoundError as exc:
        if exc.name != destination:
            raise
        raise NotImplementedError(f"unsupported scheduler module {cls.__module__}") from exc
    target = getattr(module, cls.__name__, None)
    if target is None:
        raise NotImplementedError(f"unsupported scheduler input {cls.__name__}")
    if isinstance(value, Enum):
        return target(value.value)
    if not is_dataclass(value):
        raise NotImplementedError(f"unsupported scheduler input {cls.__name__}")
    attrs = {f.name: _port(getattr(value, f.name)) for f in fields(value) if f.init}
    if cls.__name__ == "GraphExecutionConfig":
        attrs["piecewise_eager_operator_types"] = attrs.pop("piecewise_eager_workload_kinds")
    if attrs.get("backend") == "analytical_roofline_v1":
        attrs["backend"] = "communication_roofline"
    return target(**attrs)


def _transfer(src):
    from src.kernel.kernel_spec import PhysicalTransferConfig
    attrs = {f.name: getattr(src, f.name) for f in fields(PhysicalTransferConfig) if f.init}
    if attrs["backend"] == "communication_roofline":
        attrs["backend"] = "analytical_roofline_v1"
    return PhysicalTransferConfig(**attrs)


def _timed_plan(result, owners, schedule, ctx, request_bridge=None):
    if request_bridge is not None:
        from .detail_schedule import request_plan
        return request_plan(result, owners, request_bridge, _transfer)
    from src.kernel.kernel_spec import KernelKind
    from .sysprism.src.serving.kernel_lowering.execution_timeline import (
        _logical_schedule, _plan_schedule_inputs, call_reserved_resource_ids,
    )
    plan = result.physical_kernel_plan
    calls = {}
    external = False
    for call in plan.calls:
        spec = call.kernel_spec
        kind = KernelKind[spec.kind.name]
        transfer = None
        duration = result.predictions[call.call_id].t_total_s
        if kind is KernelKind.COMMUNICATION:
            transfer = _transfer(spec.transfer)
            ranks = ((transfer.source_rank, transfer.destination_rank)
                     if transfer.operation == "send_recv" else transfer.participants)
            if len({owners[call.pool_name, rank] for rank in ranks}) > 1:
                # The executor releases this operation into live ISLsim once.
                duration = None
                external = True
        calls[call.call_id] = TimedCall(call.call_id, call.pool_name, call.rank, kind,
            call_reserved_resource_ids(call), duration, spec.hardware_id, transfer)
    logical = tuple(_logical_schedule(plan, *_plan_schedule_inputs(plan)))
    if len(logical) != plan.logical_call_count:
        raise RuntimeError("incomplete SysPrism execution graph")
    native = {} if external else timeline_intervals(plan, result.execution_timeline)
    routed = {}
    pool = ctx.deployment.worker_pools[schedule.pool_name]
    parallel = pool.parallel_plan.config
    if external and parallel.enable_expert_parallel and parallel.data_parallel_size > 1:
        from .ep_routing import direct_ep_matrices
        replicas = [0] * parallel.data_parallel_size
        for row in schedule.requests:
            replicas[row.data_parallel_rank] += row.scheduled_tokens
        routed = direct_ep_matrices(
            {call.call_id:call for call in plan.calls}, ctx, schedule.pool_name, schedule.step_id,
            replica_tokens=replicas, source_nodes={n.node_id:n for n in result.workload.nodes})
    return TimedPlan(calls, logical, {"sysprism_commit": COMMIT}, native, routed)


class DetailBridge:
    """Per-Cell execution context. No reuse across deployments or simulations."""

    def __init__(self, config, deployment, plan_options):
        self.config = config
        self.deployment = deployment
        self.options = plan_options
        self.context = None
        self.disabled = None
        self.request_layout = None
        self.stats = dict(commit=COMMIT, sysprism_batches=0, legacy_batches=0, reasons={})

    def _create(self, old):
        from .sysprism.src.kernel.hardware_spec import HWSpec
        from .sysprism.src.serving.deployment.deployment_plan import build_deployment_plan
        from .sysprism.src.serving.execution import ServingExecutionContext
        from .sysprism.src.serving.workload.model_config import (
            is_validated_qwen3_moe_ep2_model_scope, load_model_config,
        )
        from .sysprism.src.serving.workload.runtime_inputs import supports_cuda_norm_declaration
        cfg = self.config
        if cfg.host_launch_profile_file:
            raise NotImplementedError("AsterMind host launch profile")
        model_path = _ROOT / cfg.model_file
        hw_path = _ROOT / cfg.hardware_file
        if (not model_path.resolve().is_relative_to(_ROOT.resolve())
                or not hw_path.resolve().is_relative_to(_ROOT.resolve())
                or not model_path.is_file() or not hw_path.is_file()):
            raise NotImplementedError("AsterMind-only hardware or model")
        model = load_model_config(model_path)
        if model.config_sha256 != old.model.config_sha256:
            raise NotImplementedError("custom model definition")
        build = build_deployment_plan
        if cfg.deployment == "pd_disagg":
            from .sysprism.src.serving.deployment.pd_disagg import build_pd_disagg_plan
            build = build_pd_disagg_plan
        deployment = build(_port(self.deployment), num_layers=model.num_hidden_layers,
                           num_experts=model.num_experts, **self.options)
        roofline = cfg.compute_mode == "roofline"
        hw = HWSpec.specification_roofline(hw_path) if roofline else HWSpec(hw_path)
        if hw.hardware_id != cfg.hardware_id:
            raise NotImplementedError("different hardware identity")
        runtime = _port(old.runtime_inputs)
        # Explicit declarations from dev's BF16 eager operator contract.
        if (model.attention_layout == "standard_gqa" and model.compute_dtype == "bf16"
                and runtime.model_execution_version == "vllm_0_30_0"
                and runtime.symbolic_forward_source in (None, "cuda_eager_inplace")
                and HWSpec.source_contract_supported("h200_partial_source_programs", cfg.hardware_id)):
            expert_reference = (is_validated_qwen3_moe_ep2_model_scope(model)
                                and model.weight_dtype == "bf16"
                                and hw.supports_source_contract("bf16_fp8_expert_source_launch_binding")
                                and all(p.parallel_plan.config.expert_parallel_size == 2
                                        for p in deployment.worker_pools.values()))
            runtime = replace(runtime, symbolic_forward_source="cuda_eager_inplace",
                              norm_source_batch_invariant=False, bf16_gemm_model="tiled_reference",
                              bf16_expert_model="triton_reference" if expert_reference else None)
        if supports_cuda_norm_declaration(runtime.model_execution_version, runtime.symbolic_forward_source,
                                          runtime.attention_kv_layout, has_draft=False):
            runtime = runtime._with_cuda_norm(model, {cfg.hardware_id})
        return ServingExecutionContext(model, deployment, {cfg.hardware_id:hw}, "heuristic",
            "operator_roofline" if roofline else "two_step", runtime, materialize_timeline_details=True)

    def _legacy(self, reason):
        self.stats["legacy_batches"] += 1
        reasons = self.stats["reasons"]
        if len(reasons) >= 16 and reason not in reasons:
            reason = "other unsupported inputs"
        reasons[reason] = reasons.get(reason, 0) + 1

    def predict(self, old, step, lengths, owners, *, request_only=False):
        if self.disabled:
            return self._legacy(self.disabled)
        if self.context is None:
            try:
                self.context = self._create(old)
            except (NotImplementedError, ValueError, FileNotFoundError) as exc:
                self.disabled = _unsupported_reason(exc)
                return self._legacy(self.disabled)
        ctx = self.context
        try:
            schedule = _port(step.schedule)
        except (NotImplementedError, ValueError) as exc:
            return self._legacy(_unsupported_reason(exc))
        pool = schedule.pool_name
        original = ctx._runtime_by_pool[pool]
        ids = step.embedding_token_ids
        if ids is None and ctx.model.attention_layout != "standard_gqa":
            from src.serving.backend.vllm import VLLMSchedulerConfig
            ids = (VLLMSchedulerConfig.dummy_token_id,) * schedule.token_count
        try:
            if ctx.model.model_type == "deepseek_v4":
                ctx._runtime_by_pool[pool] = replace(original, v4_source_prompt_lengths=lengths)
            elif ctx.model.model_type in ("glm_moe_dsa", "kimi_k2"):
                prompts = dict(zip((r.request_id for r in schedule.requests), lengths, strict=True))
                ctx._runtime_by_pool[pool] = replace(original, symbolic_source_prompt_lengths_by_request=prompts)
            result = ctx.execute_step(schedule, kv_cache_events=_port(step.kv_cache_events),
                                      embedding_token_ids=ids, model_source_inputs=_port(step.model_source_inputs))
            compact = (request_only and self.config.data_parallel_size == 1
                       and self.config.deployment == "colocated" and self.config.compute_mode == "midlayer")
            timed = _timed_plan(result, owners, schedule, ctx, self if compact else None)
        except (NotImplementedError, ValueError, FileNotFoundError) as exc:
            self.context = None
            return self._legacy(_unsupported_reason(exc))
        finally:
            ctx._runtime_by_pool[pool] = original
        self.stats["sysprism_batches"] += 1
        return timed
