"""Dynamic work on every rank, independent of the latency critical path."""
from collections import Counter, defaultdict
from . import pricing
from .work import logical_proxy

SUPPORTED = ("nvidia_a800", "nvidia_h200")


def _project(spec, hw, price, settings):
    card = hw.hardware_id
    if spec.kind.value == "KV_OFFLOAD":
        direction = "h2d" if spec.transfer.direction == "load" else "d2h"
        return dict(copy_j=pricing._rates(card)[direction] * spec.transfer.bytes,
                    partial_calls=int(spec.transfer.link != "pcie"))
    if spec.kind.value == "MEMCPY" and spec.transfer.direction == "d2d":
        n = spec.transfer.bytes
        terms = pricing._memory_terms(pricing._rates(card), n, n, n, n, 0)
        return dict(copy_j=sum(terms.values()), partial_calls=1)
    try:
        if type(spec).__module__.startswith("src."):
            from src.kernel.kernel_base import create_predictor
        else:
            from ..uni3sim.src.kernel.kernel_base import create_predictor
        e = pricing.energy_for_prediction(spec, hw, price, predictor=create_predictor(spec.kind))
    except (NotImplementedError, ValueError, KeyError, AttributeError, TypeError) as exc:
        # The original validation also retained the tensor and memory components
        # for GEMMs without a complete directional service breakdown.
        if spec.kind.value == "GEMM" and spec.dtype in ("bf16", "fp16"):
            try:
                inputs, _ = create_predictor(spec.kind).resource_input(spec, hw)
                paths = pricing._directional_memory_traffic(inputs, hw)
                work = inputs.demand_per_resource
                rates = pricing._rates(card)
                if all(p["availability"] == "available" for p in paths.values()) and work["compute_tensor"] > 0:
                    memory = pricing._memory_terms(rates, paths["l2"]["read_bytes"],
                        paths["l2"]["write_bytes"], paths["hbm"]["read_bytes"],
                        paths["hbm"]["write_bytes"], work["smem"])
                    return dict(compute_j=work["compute_tensor"] * rates["mma_" + spec.dtype],
                                memory_j=sum(memory.values()), partial_calls=1)
            except (NotImplementedError, ValueError, KeyError, AttributeError, TypeError):
                pass
        work = logical_proxy(spec, price)
        if work is not None:
            return work
        if card not in settings.unmapped_dynamic_w:
            raise RuntimeError(f"Unpriced {card} {spec.variant}: {exc}") from exc
        return dict(proxy_j=settings.unmapped_dynamic_w[card] * price.t_total_s,
                    proxy_calls=1, reason=f"{spec.kind.value}/{spec.variant}: {str(exc)[:105]}")
    return dict(compute_j=e.tensor_j + e.scalar_j + e.service_j,
                memory_j=e.smem_read_j + e.smem_write_j + e.l2_read_path_j + e.l2_write_path_j
                + e.hbm_read_delta_j + e.hbm_write_delta_j + e.l1_read_j,
                copy_j=e.transfer_j, partial_calls=int(bool(e.unpriced)))


def endpoints(transfer, owners, pool, settings):
    """Emit both GPU endpoints once. Optical/radio terminals are metered separately."""
    ranks = transfer.participants
    n, size = len(ranks), transfer.bytes
    def pair(a, b, volume):
        x, y = owners[pool, a], owners[pool, b]
        coeff = settings.intra_pj_per_byte if x == y else settings.inter_pj_per_byte
        for owner in (x, y):
            yield owner, volume * coeff * 1e-12
    if transfer.operation == "send_recv":
        yield from pair(transfer.source_rank, transfer.destination_rank, size)
    elif transfer.operation == "all_to_all" or transfer.traffic_matrix_bytes:
        matrix = transfer.traffic_matrix_bytes
        for i, a in enumerate(ranks):
            for j, b in enumerate(ranks):
                if i != j:
                    yield from pair(a, b, matrix[i][j] if matrix else size / n)
    else:
        order = transfer.ring_order or ranks
        # Equivalent ring traffic per outgoing edge. Uneven shards exclude
        # the shard local to the receiving rank for a full gather.
        for i, a in enumerate(order):
            b = order[(i + 1) % n]
            if transfer.operation == "all_reduce":
                volume = 2 * (n - 1) * size / n
            elif transfer.operation == "all_gatherv":
                volume = size - transfer.partition_bytes[ranks.index(b)]
            elif transfer.operation == "reduce_scatterv":
                volume = size - transfer.partition_bytes[ranks.index(a)]
            elif transfer.operation == "all_gather":
                volume = (n - 1) * size
            else:
                raise RuntimeError(f"Unknown collective {transfer.operation}")
            yield from pair(a, b, volume)


def add(row, values, count):
    for key, value in values.items():
        if key == "reason":
            row["proxy:" + value] += count
        else:
            row[key] += count * value


class PlanMeter:
    """One deployment. Keep a bounded set of exact immutable predictions."""
    def __init__(self, hw, settings, stats):
        self.hw, self.settings = hw, settings
        self.stats = stats.setdefault("energy", dict(evaluations=0, hits=0, fixed_replays=0))
        self.entries = {}

    def price(self, spec, prediction):
        # Never key by latency alone. Equal costs can have different memory paths.
        key = id(prediction)
        cached = self.entries.get(key)
        if cached and cached[0] is prediction and (cached[1] is spec or cached[1] == spec):
            self.stats["hits"] += 1
            return cached[2]
        item = _project(spec, self.hw, prediction, self.settings)
        self.stats["evaluations"] += 1
        if self.settings.reuse:
            if len(self.entries) >= 4096:
                self.entries.clear()
            self.entries[key] = prediction, spec, item
        return item

    def measure(self, result, owners, decode=None):
        plan = result.physical_kernel_plan
        counts = dict(getattr(result.execution_timeline, "call_occurrence_counts", ()))
        if not counts:
            counts = {c.call_id: 1 for c in plan.calls}
            for block in plan.block_repeats:
                for name in block.call_ids:
                    counts[name] += block.repeat_count - 1
        if sum(counts.values()) != plan.logical_call_count:
            raise RuntimeError("Incomplete energy occurrence map")
        totals = defaultdict(Counter)
        dynamic = Counter()
        for c in plan.calls:
            name, spec = c.call_id, c.kernel_spec
            n = counts[name]
            sat = owners[c.pool_name, c.rank]
            totals[sat]["calls"] += n
            if spec.kind.value == "COMMUNICATION":
                for target, value in endpoints(spec.transfer, owners, c.pool_name, self.settings):
                    totals[target]["communication_j"] += value * n
            elif decode is not None and name in decode.energy_roles:
                dynamic[sat, decode.energy_roles[name]] += n
            else:
                add(totals[sat], self.price(spec, result.predictions[name]), n)
        if decode is None:
            return dict(totals)
        decode.energy_template = self, dict(totals), dynamic
        return self.bind(decode, False)

    def bind(self, decode, replay=True):
        _, fixed, dynamic = decode.energy_template
        if replay:
            self.stats["fixed_replays"] += 1
        totals = {sat: row.copy() for sat, row in fixed.items()}
        for (sat, role), n in dynamic.items():
            spec, prediction = decode.energy_inputs[role]
            add(totals[sat], self.price(spec, prediction), n)
        return totals


def legacy_work(execution, plan, predictions, owners):
    """Price the actual compatibility plan when dev has no native launch."""
    from ...energy import active
    from types import SimpleNamespace
    ledger = active.get()
    if ledger is None or not predictions:
        return None
    card = plan.calls[0].kernel_spec.hardware_id
    if card not in SUPPORTED:
        return None
    bridge = getattr(execution, "sysprism_detail", None) or getattr(execution, "dev_reference", None)
    owner = bridge or execution
    meter = getattr(owner, "_legacy_energy", None)
    if meter is None:
        meter = PlanMeter(execution.hardware_by_id[card], ledger.config,
                          bridge.stats if bridge else {})
        owner._legacy_energy = meter
    return meter.measure(SimpleNamespace(physical_kernel_plan=plan, predictions=predictions,
                                         execution_timeline=None), owners)
