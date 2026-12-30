"""One scaleX40-3G HSL domain and an optional external FPGA fabric.

Sugon v2.1 pp. 4, 7, 9, 14: four HCA slots on each four-GPU tray,
one-stage Clos through seven HySWs. The tray is a PCIe placement unit,
whereas the complete supernode is one local domain for GPU collectives.
"""

from collections import Counter
from dataclasses import asdict
from math import isfinite

from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import DTYPE_BYTES, ScaleUpNetwork
from astermind.engine.compute.uni3sim.src.serving.workload.model_config import dsv4_packed_cache_transfer_interval
from .deployment_config import ScaleOutNetwork


class ScaleX40:
    GPUS = ("hygon_bw1300_144gb", "hygon_bw1300_96gb")
    TRAYS = 10
    PER_TRAY = 4
    SWITCH_CHIPS = (2, 2, 1, 2)

    def __init__(self, gpu, slots, *, hsl_fraction, hop_ns):
        if gpu.hardware_id not in self.GPUS or not gpu.is_aggregate_gpu_projection:
            raise ValueError("scaleX40-3G requires a BW1300 projection")
        if (not isinstance(slots, (tuple, list)) or not slots
                or any(type(i) is not int or not 0 <= i < self.TRAYS * self.PER_TRAY for i in slots)
                or len(slots) != len(set(slots))):
            raise ValueError("each EP rank requires a distinct GPU slot in 0..39")
        if type(hsl_fraction) not in (int, float) or not 0 < hsl_fraction <= 1:
            raise ValueError("HSL service fraction must be in (0, 1]")
        if type(hop_ns) not in (int, float) or not isfinite(hop_ns) or hop_ns < 0:
            raise ValueError("HSL hop delay must be finite and nonnegative")
        self.slots, self.gpu = tuple(slots), gpu
        self.hop_ns = hop_ns
        self.trays = tuple(i // self.PER_TRAY for i in slots)
        # Only ring AllReduce is used by this replicated EP program. The
        # communication owner adds the installed delay once per collective.
        self.rounds = 2 * (len(slots) - 1)
        rate = gpu.analytical_link_bandwidth_bytes_s("hsl") * hsl_fraction
        self.ring = gpu.require_scale_up_group(len(slots), scale_up=ScaleUpNetwork(
            "hsl", rate, hop_ns * self.rounds, self.TRAYS * self.PER_TRAY))

    def expert_network(self, *, ports_per_tray, port_bytes_s, latency_ns):
        """Assume one nonblocking 400 Gb/s or slower port per assigned slot group."""
        if type(ports_per_tray) is not int or not 1 <= ports_per_tray <= self.PER_TRAY:
            raise ValueError("each tray has one to four assigned HCA slots")
        if type(port_bytes_s) not in (int, float) or not 0 < port_bytes_s <= 50e9:
            raise ValueError("this scenario supports up to 400 Gb/s per GPU-side port")
        ports = tuple(f"tray{tray}:nic{slot % self.PER_TRAY % ports_per_tray}"
                      for tray, slot in zip(self.trays, self.slots, strict=True))
        network = ScaleOutNetwork("roce", port_bytes_s, latency_ns, ports)
        network.validate_placement(self.trays)
        return network

    def manifest(self):
        capacity = self.gpu.resource_by_role("dram").size_bytes
        return dict(compute_trays=self.TRAYS, gpus_per_tray=self.PER_TRAY, hysw_per_switch_node=self.SWITCH_CHIPS,
                    hsl_topology="single_stage_clos", hsl_ring=self.ring.manifest(), hop_ns=self.hop_ns,
                    rounds_per_all_reduce=self.rounds, slot_by_rank=self.slots, tray_by_rank=self.trays,
                    installed_hbm_bytes=capacity * self.TRAYS * self.PER_TRAY,
                    selected_hbm_bytes=capacity * len(self.slots),
                    pcie_bytes_s=self.gpu.analytical_link_bandwidth_bytes_s("pcie"),
                    assumption="Nonblocking HSL with one shared directional endpoint per GPU across all seven HySWs")


class ScaleX40PD:
    """Two disjoint replicated-EP instances, one pool for each stage."""

    def __init__(self, prefill, decode, *, placement, ports_per_tray, port_bytes_s,
                 one_way_ns, kv_one_way_ns=None):
        if (not isinstance(prefill, ScaleX40) or not isinstance(decode, ScaleX40)
                or prefill.gpu is not decode.gpu or placement not in ("same_node", "cross_node")):
            raise ValueError("PD requires two ScaleX40 pools of one GPU type and a node placement")
        if one_way_ns is None:
            raise ValueError("PD requires a numeric one-way FPGA delay")
        self.prefill, self.decode, self.placement = prefill, decode, placement
        self.expert_network = decode.expert_network(ports_per_tray=ports_per_tray,
            port_bytes_s=port_bytes_s, latency_ns=one_way_ns)
        if placement == "same_node":
            if set(prefill.slots) & set(decode.slots):
                raise ValueError("same-node PD pools must have disjoint slots")
            if (prefill.ring.bandwidth_bytes_s != decode.ring.bandwidth_bytes_s
                    or prefill.hop_ns != decode.hop_ns or kv_one_way_ns is not None):
                raise ValueError("same-node KV uses the common HSL rate and hop delay")
            self.tx = tuple(f"hsl:{slot}" for slot in prefill.slots)
            self.rx = tuple(f"hsl:{slot}" for slot in decode.slots)
            self.link, self.rate, self.delay_ns = "hsl", decode.ring.bandwidth_bytes_s, decode.hop_ns
        else:
            if kv_one_way_ns is None:
                raise ValueError("cross-node PD requires an explicit one-way KV delay")
            source = prefill.expert_network(ports_per_tray=ports_per_tray, port_bytes_s=port_bytes_s,
                                            latency_ns=kv_one_way_ns)
            # Identical tray numbers on different supernodes are distinct ports.
            # The receiver is the very same NIC used for later expert responses.
            self.tx = tuple(f"prefill:{port}" for port in source.rank_nic_ids)
            self.rx = self.expert_network.rank_nic_ids
            self.link, self.delay_ns = source.link, source.latency_ns
            self.rate = min(source.bandwidth_bytes_s, decode.gpu.analytical_link_bandwidth_bytes_s("pcie"))

    def manifest(self):
        nodes = 1 if self.placement == "same_node" else 2
        p, d = self.prefill.manifest(), self.decode.manifest()
        return dict(placement=self.placement, nodes=nodes, prefill=dict(p, node=0), decode=dict(d, node=nodes - 1),
                    installed_hbm_bytes=nodes * p["installed_hbm_bytes"],
                    selected_hbm_bytes=p["selected_hbm_bytes"] + d["selected_hbm_bytes"])

    def handoff(self, model, prompt_tokens, batch_size):
        """Send one packed snapshot to each D replica, with no multicast."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("expected positive batch_size")
        if type(prompt_tokens) is not int or not 1 <= prompt_tokens < model.max_position_embeddings:
            raise ValueError("PD prompt must leave room for a decode step")
        groups = model.dsv4_pd_packed_cache_groups(prompt_tokens)
        packed = sum(group.payload_bytes for group in groups)
        # The receiving scheduler already knows request identity, context
        # and placement. Carry P's sampled ID (vLLM 0.30 v1/sample/sampler.py)
        # with each replica. Scale bytes are part of the packed records.
        token_bytes = DTYPE_BYTES["int32"]
        payload = packed + token_bytes
        pages = {}
        for group in groups:
            lo, hi = dsv4_packed_cache_transfer_interval(group, prompt_tokens)
            # Counterfactual copy of only the source pages containing
            # actual records. No empty tail page or new decode slot.
            block = group.block_tokens
            count = 0 if hi == lo else -(-hi // block) - lo // block
            pages[group.kind] = dict(token_start=lo, token_end=hi, pages_per_layer=count,
                                     bytes=count * group.page_bytes * len(group.layer_indices))

        tx, rx = Counter(), Counter()
        copies = []
        for dst, port in enumerate(self.rx):
            src = dst % len(self.tx)
            tx[self.tx[src]] += payload * batch_size
            rx[port] += payload * batch_size
            copies.append(dict(prefill_rank=src, decode_rank=dst, source=self.tx[src],
                               destination=port, bytes=payload * batch_size))
        return dict(link=self.link, effective_bytes_s=self.rate, one_way_ns=self.delay_ns,
                    cache_wire_semantics="packed_logical_states_v1", batch_size=batch_size,
                    groups_per_request=[asdict(g) for g in groups], source_pages_per_request=pages,
                    whole_page_copy_bytes_per_replica=sum(p["bytes"] for p in pages.values()),
                    packed_cache_bytes_per_replica=packed, sampled_token_bytes_per_replica=token_bytes,
                    bytes_per_request_per_replica=payload,
                    copies=copies, tx_bytes=dict(tx), rx_bytes=dict(rx), total_bytes=sum(tx.values()))
