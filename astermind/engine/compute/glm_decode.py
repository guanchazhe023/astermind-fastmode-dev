"""Cell-local GLM Decode replay from a native Two-step batch.

Keep the actual TP/PP schedule and communication ports. Only attention and
routed expert times vary in the supported single-token Decode contract.
"""
from dataclasses import replace
from types import SimpleNamespace

from astermind.engine.clock import ticks
from .detail_schedule import RequestPlan, _Run
from .uni3sim.src.serving.kernel_lowering import kernel_predict as kp
from .uni3sim.src.serving.workload import runtime_inputs as ri
from .moe_reuse import ExpertCache, uniform_counts
from .uni3sim.src.kernel.prediction_cache import PredictionPreparation, prediction_cache_scope
from .uni3sim.src.serving._reuse import _BYPASS_REUSE

GLM53 = "3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69"


def eligible(ctx, cfg, schedule, step):
    routing = ctx.runtime_inputs.expert_routing
    return (ctx.model.config_sha256 == GLM53 and cfg.hardware_id == "nvidia_h200"
            and not cfg.enable_expert_parallel and cfg.sequence_parallel_size == 1
            and ctx.compute == "two_step" and ctx.launch == "heuristic"
            and not _BYPASS_REUSE.get() and not step.kv_cache_events
            and step.model_source_inputs is None and not schedule.is_transfer_only
            and routing is not None and routing.source_kind == "explicit_assumption"
            and routing.distribution == ri._UNIFORM_ROUTING_DISTRIBUTION
            and routing.algorithm == ri._SEEDED_ROUTING_ALGORITHM
            and schedule.requests and all(
                r.phase == "decode" and r.scheduled_tokens == r.raw_model_output_tokens == 1
                and r.computed_tokens > 0 and not r.resumed_from_preemption
                and not r.recomputed_tokens and r.mtp_proposer_mode == "disabled"
                and not r.mtp_proposed_tokens and not r.mtp_verified_tokens
                for r in schedule.requests))


def _histogram(ctx, schedule, tp, stats, first_rank=0):
    # In the native trace each pipeline stage seeds its own TP group.
    route = ctx.runtime_inputs.expert_routing
    width = len(schedule.requests)
    group = ri._shared_routing_group_id(
        step_id=schedule.step_id, layer_index=3, tokens=width, num_experts=256, topk=8,
        model_config_sha256=ctx.model.expert_routing_assumption_semantics_sha256,
        pool_name=schedule.pool_name, tensor_parallel_size=tp, expert_parallel_size=1,
        expert_rank_group=(first_rank,), expert_placement_strategy="linear")
    args = dict(source_id=route.source_id, root_seed=route.root_seed,
                moe_invocation_id=group, distribution=route.distribution)
    prefix = ri._seeded_routing_prefix(width, 256, 8, **args)
    try:
        counts = uniform_counts(prefix + b":", width)
    except (OSError, RuntimeError):
        counts = None
    if counts is None:
        stats["python_routes"] += int(first_rank == 0)
        return ri.seeded_expert_token_counts(width, 256, 8, **args)
    stats["native_routes"] += int(first_rank == 0)
    return counts


def _overlap(call, prices, hw):
    if not kp._concurrent_w1_eligible(call.kernel_spec, hw):
        return False
    prefix = call.call_id.removesuffix("routed")
    parts = prices[call.call_id].t_per_group
    ready = prices[prefix+"router"].t_total_s + prices[prefix+"route"].t_total_s
    ready += parts["fp8_expert/input_fp8_quant"] + parts["fp8_expert/moe_fill"]
    shared = prices[prefix+"shared:gate-up"].t_total_s + prices[prefix+"shared:silu-mul"].t_total_s
    quant = prices[prefix+"shared:down"].t_per_group["trtllm_scale_1x128"]
    return kp._glm_shared_quantizer_overlaps_w1(ready, shared, quant)


class DecodePlan:
    def __init__(self, ctx, cfg, schedule, result, timed, stats):
        self.tp = cfg.tensor_parallel_size
        self.hw = ctx.hardware_by_id[cfg.hardware_id]
        self.stats = stats
        self.attention = {}
        self.energy_inputs = {}
        self.energy_template = None
        self.cache = ExpertCache()
        self.preparation = PredictionPreparation()
        ports = {}
        self.experts = {}
        prices = result.predictions
        # The three layer types are dense/full, MoE/full and MoE/shared.
        # Keep first-use metadata separate, including at each PP boundary.
        for call in result.physical_kernel_plan.calls:
            spec = call.kernel_spec
            if spec.variant in ("dsa_sparse_decode", "dsa_indexer_decode"):
                attrs = spec.attributes
                if attrs["topk_capacity"] != 2048 or "reused_selection_kv_lens" in attrs:
                    raise ValueError("unsupported indexer")
                key = (spec.variant, attrs.get("indexer_type"),
                       prices[call.call_id].t_per_group.get("schedule_metadata"))
                self.attention.setdefault(key, spec)
                ports[call.call_id] = key
            elif spec.variant == "routed_experts":
                first = call.rank - call.rank % self.tp
                if first not in self.experts:
                    if not kp._bound_fp8_source_call(call):
                        raise ValueError("unbound expert")
                    self.experts[first] = call, _overlap(call, prices, self.hw)
                ports[call.call_id] = ("expert", first)
        if not self.experts or not self.attention:
            raise ValueError("incomplete GLM plan")
        initial = self._prices(ctx, schedule, check=True)
        for name, role in ports.items():
            if abs(initial[role] - prices[name].t_total_s) > 1e-14:
                raise ValueError("stage prediction contract differs")
        self.energy_roles = ports
        self.calls = timed.calls
        if timed.native:
            # One satellite. Retain the ordered critical chain, including TP
            # collectives and the exact fixed prices of all other kernels.
            end = result.execution_timeline.duration_s
            chain = []
            for iv in sorted(result.execution_timeline.intervals, key=lambda x: x.end_time_s, reverse=True):
                if iv.end_time_s == end and iv.start_time_s < end:
                    value = prices[iv.call_id].t_total_s
                    if iv.start_time_s + value != end:
                        raise ValueError("non-additive interval")
                    chain.append(ports.get(iv.call_id, float(value)))
                    end = iv.start_time_s
            if end or sum(chain.count(("expert", rank)) for rank in self.experts) != 75:
                raise ValueError("unsupported critical chain")
            self.chain = tuple(reversed(chain))
        else:
            # Keep release dependencies, never the completion of an ISL send.
            self.chain = None
            if not isinstance(timed.logical, _Run):
                raise ValueError("unknown transfer layout")
            self.layout = timed.logical.layout
            self.prices = timed.logical.prices
            self.slots = [(i, ports[name]) for i, (name, _) in enumerate(self.layout.keys) if name in ports]

    def _predict(self, spec):
        return kp.predict(spec, self.hw, "two_step")

    def _prices(self, ctx, schedule, check=False):
        with prediction_cache_scope(preparation=self.preparation):
            return self._price_dynamic(ctx, schedule, check)

    def _price_dynamic(self, ctx, schedule, check):
        kv = tuple(r.computed_tokens + 1 for r in schedule.requests)
        selected = tuple(min(n, 2048) for n in kv)
        prices = {}
        for role, spec in self.attention.items():
            attrs = dict(spec.attributes, kv_lens=kv)
            if "selected_kv_lens" in attrs:
                attrs["selected_kv_lens"] = selected
            shape = dict(spec.shape, kv_len=max(kv), topk=max(selected))
            bound = replace(spec, shape=shape, attributes=attrs)
            price = self._predict(bound)
            self.energy_inputs[role] = bound, price
            prices[role] = price.t_total_s
        for first, (call, overlap) in self.experts.items():
            counts = _histogram(ctx, schedule, self.tp, self.stats, first)
            spec = call.kernel_spec
            if check and tuple(spec.attributes["tokens_per_expert"]) != counts:
                raise ValueError("expert draw differs")
            attrs = dict(spec.attributes, tokens_per_expert=counts, local_tokens_per_expert=counts)
            current = SimpleNamespace(kernel_spec=replace(spec, attributes=attrs),
                                      source_launches=call.source_launches, call_id=call.call_id)
            expert_price = kp._predict_bound_fp8_source_call(
                current, lambda spec: self.cache.predict(spec, self._predict),
                shared_expert_quantizer_in_flight=overlap)
            self.energy_inputs["expert", first] = current.kernel_spec, expert_price
            prices["expert", first] = expert_price.t_total_s
        return prices

    def predict(self, ctx, schedule):
        current = self._prices(ctx, schedule)
        energy = self.energy_template[0].bind(self) if self.energy_template else None
        if self.chain is not None:
            total = 0.0
            for part in self.chain:
                total += part if isinstance(part, float) else current[part]
            return RequestPlan({}, (), None, {"duration": total}, energy=energy)
        updates = {role: ticks(value) for role, value in current.items()}
        prices = self.prices.copy()
        for i, role in self.slots:
            prices[i] = updates[role]
        return RequestPlan(self.calls, _Run(self.layout, prices), None, {}, energy=energy)
