"""Static Flash expert placement for replicated tokens and a switched FPGA pool."""

from collections import Counter
from dataclasses import astuple, replace

from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, linear_expert_partition
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import ScaleOutNetwork
from astermind.engine.compute.uni3sim.src.serving.kernel_lowering.physical_storage import ExpertWeights
from .model_config import DEEPSEEK_V4_FLASH_CONFIG_SHA256
from .runtime_inputs import seeded_expert_routes, seeded_expert_token_counts


def project_flash_routes(spec, model, *, layer, rows, ordinals, token_ids, seed):
    """Bind each score draw to a request and prefix, independent of batching.

    Token-ID layers keep their shared lookup. For score layers, an explicit
    transcript retains its own draws when an earlier or later batch finishes.
    """
    if (model.config_sha256 != DEEPSEEK_V4_FLASH_CONFIG_SHA256
            or spec.kind is not KernelType.FUSED_MOE or spec.variant != "routed_experts"
            or spec.attributes["expert_parallel_size"] != 1
            or spec.shape["experts"] != model.num_experts or spec.shape["topk"] != model.num_experts_per_tok
            or type(layer) is not int or not 0 <= layer < model.num_hidden_layers
            or not rows or len(rows) != len(ordinals) or len(set(ordinals)) != len(ordinals)
            or any(type(i) is not int or i < 0 for i in ordinals)
            or not isinstance(token_ids, (tuple, list)) or not token_ids or len(token_ids) != spec.shape["tokens"]
            or sum(r.scheduled_tokens for r in rows) != len(token_ids)
            or any(r.computed_tokens + r.scheduled_tokens > model.max_position_embeddings for r in rows)
            or any(type(token) is not int or not 0 <= token < model.vocab_size for token in token_ids)):
        raise ValueError("layer routing requires a complete Flash expert call with scheduled token IDs")
    options = dict(num_experts=model.num_experts, topk=model.num_experts_per_tok,
                   source_id="flash_layer_uniform", root_seed=seed)
    counts = Counter()
    per_request = []
    offset = 0
    for row, ordinal in zip(rows, ordinals, strict=True):
        end = offset + row.scheduled_tokens
        if layer < model.num_hash_layers:
            local = Counter()
            for token, multiplicity in Counter(token_ids[offset:end]).items():
                selected, = seeded_expert_routes(1, **options, moe_invocation_id=f"layer-{layer}:token-{token}")
                for expert in selected:
                    local[expert] += multiplicity
        else:
            # A virtual batch of the entire equal-length stream has one
            # stable request-major row range for this prefix. Read just
            # that range even when arrivals cause the batch to split.
            hist = seeded_expert_token_counts(row.scheduled_tokens, **options,
                moe_invocation_id=f"layer-{layer}:prefix-{row.computed_tokens}",
                token_offset=ordinal * row.scheduled_tokens)
            local = {i: n for i, n in enumerate(hist) if n}
        counts.update(local)
        per_request.append(tuple(sorted(local.items())))
        offset = end
    total = tuple(counts[i] for i in range(model.num_experts))
    projected = replace(spec, attributes={**spec.attributes, "tokens_per_expert": total,
                                          "local_tokens_per_expert": total})
    return projected, tuple(per_request)


class FlashExpertOffload:
    """A chip owns a contiguous expert interval, served by one GPU rank.

    Every EP rank already has all token inputs and routing weights. A rank
    sends only its chips' rows, ordered by expert. The return DMA scatters
    into zero-initialized BF16 slots. Local weighted sums feed the same EP
    reduction as on GPUs. Descriptors and controller startup are unbound.
    """

    def __init__(self, model, gpu, fpga, *, cards, network, groups_per_chip=1):
        if (model.config_sha256 != DEEPSEEK_V4_FLASH_CONFIG_SHA256 or model.is_dspark_draft
                or model.model_type != "deepseek_v4" or model.expert_dtype != "fp4"
                or model.compute_dtype != "bf16" or model.num_experts_per_tok != 6):
            raise ValueError("expert offload requires the V4 Flash MXFP4 target and BF16 activations")
        if (not isinstance(gpu, HWSpec) or not gpu.is_aggregate_gpu_projection
                or not isinstance(fpga, HWSpec) or not fpga.supports_source_contract(
                    "programmed_mxfp4_fp8_expert_service")):
            raise ValueError("requires projected GPU and programmed FPGA hardware")
        if not fpga.fpga_execution["receive_compute_send_overlap"]:
            raise ValueError("expert staging requires independent receive, compute and transmit engines")
        if type(cards) is not int or cards < 1:
            raise ValueError("expected positive FPGA card count")
        if (not isinstance(network, ScaleOutNetwork) or network.link != "roce"
                or network.latency_ns is None or any(n.startswith("fpga:") for n in network.rank_nic_ids)):
            raise ValueError("declare GPU RoCE ports and one-way delay separately from FPGA ports")
        self.model, self.gpu, self.fpga = model, gpu, fpga
        self.network = network
        self.chips = cards * fpga.fpga_execution["chips_per_card"]
        if self.chips > model.num_experts:
            raise ValueError("more FPGA chips than experts")
        self.owners = tuple(linear_expert_partition(model.num_experts, self.chips, chip)
                            for chip in range(self.chips))
        if type(groups_per_chip) is not int or not 1 <= groups_per_chip <= min(map(len, self.owners)):
            raise ValueError("groups_per_chip must give each group at least one expert on every chip")
        self.groups_per_chip = groups_per_chip
        # Group-major issue order. Each expert and its rows stay in one group.
        self.groups = tuple(
            (chip, group, owned[group * len(owned) // groups_per_chip:(group + 1) * len(owned) // groups_per_chip])
            for group in range(groups_per_chip) for chip, owned in enumerate(self.owners))
        self.dispatchers = tuple(chip % len(network.rank_nic_ids) for chip in range(self.chips))
        self.rate = min(network.bandwidth_bytes_s, gpu.analytical_link_bandwidth_bytes_s("pcie"),
                        gpu.roofline_dram_peak_bytes_per_s, fpga.interconnect["roce_bw_bytes_s"])

    def capacity(self, *, batch_size=1):
        """Reserve per-chip workspace for one decode row per active request."""
        m = self.model
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("expected positive batch_size")
        experts = len(self.owners[0])
        slots = batch_size * min(experts, m.num_experts_per_tok)
        # Per-chip input, output and return pack plus gate/up and activation.
        workspace = 2 * slots * (3 * m.hidden_size + 3 * m.moe_intermediate_size)
        staging = 2 * slots * m.hidden_size * 2  # separate input and output
        weights = sum(astuple(ExpertWeights.mxfp4(experts, m.hidden_size, m.moe_intermediate_size)))
        resident = m.num_hidden_layers * weights
        hbm = self.fpga.resource_by_role("dram").size_bytes
        ddr = self.fpga.resource_by_role("ddr").size_bytes
        return dict(chips=self.chips, dispatcher_by_chip=self.dispatchers,
                    experts_by_chip=self.owners, groups_per_chip=self.groups_per_chip,
                    scope="decode", hardware=self.fpga.hardware_id,
                    gpu_ports=self.network.rank_nic_ids, port_bytes_s=self.network.bandwidth_bytes_s,
                    effective_bytes_s=self.rate, one_way_ns=self.network.latency_ns,
                    max_weights_per_chip=resident, workspace_bytes=workspace,
                    max_hbm_bytes=resident + workspace, hbm_bytes_per_chip=hbm,
                    max_ddr_bytes=staging, ddr_bytes_per_chip=ddr,
                    native_admission="unbound", projected_fits=resident + workspace <= hbm and staging <= ddr)
