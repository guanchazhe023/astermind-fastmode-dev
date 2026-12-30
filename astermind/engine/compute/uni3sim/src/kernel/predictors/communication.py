"""Zero-fit analytical communication Roofline and backend dispatch."""

from collections import Counter
import math

from astermind.engine.compute.uni3sim.src.kernel.kernel_base import KernelPredictor, predict
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import (
    DECLARED_TP_RING_DTYPES, DTYPE_BYTES,
    KernelType,
    KernelCost,
    KernelSpec,
    PhysicalTransferConfig,
    VLLM_GLM_ALLREDUCE_BF16_ROW_BYTES,
    VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM,
    VLLM_MNNVL_LAMPORT,
    VLLM_TORCH_SYMM_MEM_ALLREDUCE,
)
from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionDiagnostics
from astermind.engine.compute.uni3sim.src.kernel.predictors.common import prediction_from_ns


BILATERAL_BANDWIDTH_ROLES = (
    "communication_sender_endpoint", "communication_receiver_endpoint", "communication_fabric")
NODE_BANDWIDTH_ROLES = ("communication_sender_endpoint", "communication_receiver_endpoint",
    "communication_node_tx", "communication_node_rx")


def collective_endpoint_bytes(transfer, *, remote=True):
    """Directed byte loads on either side of the node boundary, in rank order."""
    nodes = transfer.collective_node_ids
    ranks = transfer.participants
    count = len(ranks)
    if not nodes:
        if remote:
            raise ValueError("collective endpoint accounting requires node placement")
        if transfer.traffic_matrix_bytes:
            matrix = transfer.traffic_matrix_bytes
            loads = {(rank, "tx"): sum(row) for rank, row in zip(ranks, matrix, strict=True)}
            loads.update({(rank, "rx"): sum(column) for rank, column in zip(ranks, zip(*matrix), strict=True)})
            return loads
        if transfer.operation == "send_recv":
            return {(transfer.source_rank, "tx"): transfer.bytes, (transfer.destination_rank, "rx"): transfer.bytes}
        # One switch domain. Keep the existing ideal ring's fractional
        # stripes and the exact per-owner variable partition extents.
        if transfer.operation == "all_reduce":
            volume = 2 * (count - 1) / count * transfer.bytes
            return {(rank, lane): volume for rank in ranks for lane in ("tx", "rx")}
        nodes = (0,) * count
    if transfer.operation in ("all_reduce", "all_gather"):
        hosts = len(set(nodes))
        local = count // hosts
        if transfer.operation == "all_reduce":
            # Each reduce-scatter and gather stage uses the largest stripe
            # on its grid, as in ProtoBridge's hierarchical traffic model.
            width = count if remote else local
            stripe = (transfer.bytes + width - 1) // width
            volume = 2 * ((hosts if remote else local) - 1) * stripe
        else:
            # AllGather joins the local inputs first. Each rank then sends
            # the complete node chunk to its peer on every other host.
            volume = (local * (hosts - 1) if remote else local - 1) * transfer.bytes
        return {(rank, direction): volume
                for rank in ranks for direction in ("tx", "rx")}

    # A direct gather broadcasts the owner's partition. A sum-scatter
    # reverses the edges. All-to-all sends an equal chunk to each peer.
    sizes = transfer.partition_bytes
    if transfer.operation == "all_to_all":
        sizes = ((transfer.bytes // count if transfer.collective_node_ids else transfer.bytes / count),) * count
    elif transfer.operation not in ("all_gatherv", "reduce_scatterv"):
        raise NotImplementedError(f"no endpoint traffic for {transfer.operation}")
    members, totals = Counter(nodes), Counter()
    for node, size in zip(nodes, sizes, strict=True):
        totals[node] += size
    total = sum(sizes)
    result = {}
    for rank, node, size in zip(ranks, nodes, sizes, strict=True):
        tx = (count - members[node] if remote else members[node] - 1) * size
        rx = total - totals[node] if remote else totals[node] - size
        if transfer.operation == "reduce_scatterv":
            tx, rx = rx, tx
        result[rank, "tx"], result[rank, "rx"] = tx, rx
    return result


def _physical_port_work(transfer):
    """Propagate the endpoint load onto every port of the same path."""
    if not transfer.collective_node_ids and transfer.scale_up is None:
        return tuple((key, rate, transfer.bytes) for key, rate in transfer.io_resources)
    loads = {}
    for remote, prefix, enabled in ((True, "gpu", transfer.collective_node_ids), (False, "peer", transfer.scale_up)):
        if enabled:
            loads.update({f"io:{prefix}:{rank}:{lane}": size
                for (rank, lane), size in collective_endpoint_bytes(transfer, remote=remote).items() if size})
    volume = None
    work = []
    for key, rate in transfer.io_resources:
        if key.startswith(("io:gpu:", "io:peer:")):
            if key not in loads:
                raise ValueError("unexpected collective GPU endpoint")
            volume = loads.pop(key)
        if volume is None:
            raise ValueError("each collective path starts at its GPU endpoint")
        work.append((key, rate, volume))
    if loads:
        raise ValueError("missing collective GPU endpoint")
    return tuple(work)


def streaming_io_prediction(transfer, predicted, hardware):
    """Pipeline one predicted stream through its declared physical ports."""
    from dataclasses import replace
    if not transfer.bytes:
        return predicted
    services = {"io_stream": predicted.t_total_s}
    paths = _physical_port_work(transfer)
    if transfer.link == "infiniband" and transfer.communication == "protobridge_surrogate":
        from astermind.engine.compute.uni3sim.src.kernel.predictors.protobridge.adapter import gpudirect_services
        physical = gpudirect_services(paths, hardware)
    else:
        physical = ((key, payload / rate) for key, rate, payload in paths)
    for key, service in physical:
        if (transfer.port_bandwidth_bytes_s is not None and transfer.operation == "send_recv"
                and key.startswith("io:nic:") and not paths[0][0].startswith("io:gpu:")):
            # A link-only pipeline reserves its two NICs for one message,
            # including the declared delay or protocol. An optional switch
            # may further throttle the stream, but cannot free a port sooner.
            service = max(service, predicted.t_total_s)
        services[key] = (services[key] if key in services else 0.0) + service
    duration = max(services.values())
    return replace(predicted, t_total_s=duration, t_per_resource=services,
        t_per_group={predicted.bottleneck_group: duration})


def direct_switch_collective_logical_work(kernel: KernelSpec):
    """Endpoint byte loads of an explicitly routed, nonblocking switch call.

    Two GPUs sharing one NIC share its physical TX/RX capacity. Even traffic
    between those GPUs follows the declared switch program; no unbound fast
    local path is inserted. Full-duplex TX and RX are independent services.
    """
    transfer = kernel.transfer
    if kernel.kind is not KernelType.COMMUNICATION or transfer is None or not transfer.traffic_matrix_bytes:
        raise ValueError("direct-switch work requires its explicit traffic-matrix collective")
    # HSL is per card. Only an explicitly port-routed switch groups ranks.
    ports = transfer.participants if transfer.link == "hsl" else transfer.participant_nic_ids
    tx, rx = Counter(), Counter()
    loads = collective_endpoint_bytes(transfer, remote=False)
    for rank, port in zip(transfer.participants, ports, strict=True):
        tx[port] += loads[rank, "tx"]
        rx[port] += loads[rank, "rx"]
    return {"payload_bytes": transfer.bytes, "nic_tx_bytes": dict(tx), "nic_rx_bytes": dict(rx),
        "max_nic_load_bytes": max((*tx.values(), *rx.values())),
        "limitations": ("declared_direct_switch_traffic_not_a_discovered_collective_library_algorithm",
            "endpoint_capacity_lower_bound_nonblocking_switch_no_protocol_efficiency_inferred",
            "one_collective_startup_separate_from_bandwidth_service_not_per_rank_or_packet")}


def _declared_tp_ring(kernel, hardware):
    """Synchronous store-and-forward ring reference, one full-duplex port per rank.

    Reduce-scatter partitions the complete input. All-gather forwards a
    rank's local contribution per round. Within a round, TX/RX, local
    memory traffic, and arithmetic stream concurrently on distinct resources.
    """
    transfer = kernel.transfer
    ranks = len(transfer.participants)
    width = DTYPE_BYTES[DECLARED_TP_RING_DTYPES[transfer.implementation]]
    reduce = transfer.operation == "all_reduce"
    elements = transfer.bytes // width
    # A synchronous round cannot finish until its largest chunk finishes.
    chunk = width * ((elements + ranks - 1) // ranks) if reduce else transfer.bytes
    send = chunk / hardware.analytical_link_bandwidth_bytes_s("nvlink")
    read_rate, write_rate = (hardware.dram_capacity_for_access(access, active_units=hardware.num_compute_units,
        sm_freq_hz=hardware.nominal_sm_freq_hz, dram_freq_hz=hardware.nominal_dram_freq_hz)
        for access in ("read", "write"))
    signal = hardware.interconnect["nvlink_signal_latency_ns"]
    signal_s = 0 if signal is None else signal * 1e-9
    # TX and RX are full duplex. Local source reads and result writes share
    # the GPU memory interface. The reduction consumes a second local input.
    rounds = ranks - 1
    phases, resources = {}, {}
    for name, reduction in (("reduce_scatter", True), ("all_gather", False)) if reduce else (("all_gather", False),):
        memory = chunk * ((2 if reduction else 1) / read_rate + 1 / write_rate)
        add = (chunk // width) / hardware.resource_by_role("compute_fma").capacity if reduction else 0
        phases[name] = rounds * (signal_s + max(send, memory, add))
        resources[name + "_link"] = rounds * send
        resources[name + "_local_memory"] = rounds * memory
        if reduction:
            resources[name + "_adds"] = rounds * add
    duration = sum(phases.values())
    limitations = ("explicit_synchronous_ring_reference_native_collective_provider_channels_and_protocol_unobserved",
        "per_rank_single_aggregate_NVLink_port_full_duplex_uniform_store_and_forward_buffer_reference",
        "native_launch_and_protocol_startup_unbound",
        "unmeasured_NVLink_signal_latency_omitted" if signal is None else "configured_signal_latency_per_dependent_round")
    diagnostic = PredictionDiagnostics(compute_time_s={}, memory=(), memory_access_classes=(), memory_arbitration=(),
        pipeline=None, critical_path=tuple(phases), support_level="partial", limitations=limitations)
    return KernelCost(duration, phases, 0, "communication", resources, diagnostics=diagnostic)


def _vllm_mnnvl_lamport_link_bound(transfer, hardware):
    if not hardware.supports_source_contract(VLLM_MNNVL_LAMPORT) or hardware.roofline_only:
        raise NotImplementedError("MNNVL Lamport requires the native H200 profile")
    # AG multicasts one packed shard and receives one from each peer.
    # RS sends one partition to each peer and receives one contribution from
    # each peer for its own partition. The full-duplex link separates directions.
    shard_bytes = transfer.bytes if transfer.operation == "all_gather" else transfer.partition_bytes[0]
    link_s = (len(transfer.participants) - 1) * shard_bytes / hardware.analytical_link_bandwidth_bytes_s("nvlink")
    resource = "communication"
    diagnostics = PredictionDiagnostics(compute_time_s={}, memory=(), memory_access_classes=(),
        memory_arbitration=(), pipeline=None, critical_path=(resource,), support_level="partial",
        limitations=("vllm_mnnvl_lamport_NVLink_payload_capacity_lower_bound",
            "kernel_admission_rank_readiness_flag_polling_and_epoch_retirement_unpriced",
            "local_staging_packed_reduction_and_programmatic_launch_overlap_unpriced"))
    return KernelCost(link_s, {resource: link_s}, 0.0, resource, {resource: link_s},
        diagnostics=diagnostics)


def _vllm_mnnvl_fused_norm_bound(transfer, hardware, *, include_device_span):
    """Necessary work of the FlashInfer 0.6.18.post1 MNNVL AUTO source."""
    ranks = len(transfer.participants)
    payload = transfer.bytes
    row_bytes = VLLM_GLM_ALLREDUCE_BF16_ROW_BYTES
    rows = payload // row_bytes
    # trtllm_mnnvl_ar.py selects one-shot by global input size, not the
    # vLLM per-rank workspace budget. The latter controls admission only.
    if ranks * payload <= 1024**2:
        strategy = "one_shot"
        # Each rank publishes its input once and receives every peer's input.
        link_bytes = (ranks - 1) * payload
    else:
        strategy = "two_shot"
        # trtllm_mnnvl_allreduce.cuh assigns row i to i % ranks. A rank
        # receives ranks-1 partials per owned row, then one result per
        # unowned row. Its combined receive load is greatest at the largest
        # owner. It is at least the transmit load with multicast injection.
        owned_rows = (rows + ranks - 1) // ranks
        link_bytes = ((ranks - 1) * owned_rows + rows - owned_rows) * row_bytes
    # Input, residual, and at least one gamma row are read. Normalized output
    # and new residual are written once. Use the optimistic aggregate local
    # cache port capacity and omit staging and dirty-workspace traffic.
    local_bytes = 4 * payload + row_bytes
    services = {
        f"nvlink_{strategy}": link_bytes / hardware.analytical_link_bandwidth_bytes_s("nvlink"),
        "local_tensor_access": local_bytes / hardware.resource_by_role("l1_cache").capacity,
    }
    pipeline = {}
    if include_device_span:
        from astermind.engine.compute.uni3sim.src.kernel.formula import small_kernel_span_floor_s

        # FlashInfer adjustGridConfig packs eight BF16 values per thread.
        # A 6144-wide row has 768 packed threads, divisible by every
        # supported cluster width (1, 2, 4, 8), with at least 96 threads
        # per CTA. The underfill rule selects the largest width that fits
        # the full token grid on the chip, or one CTA per row otherwise.
        cluster = max(width for width in (1, 2, 4, 8)
            if width == 1 or rows * width <= hardware.num_compute_units)
        services["fused_norm_device_span_floor"] = small_kernel_span_floor_s(
            hardware, rows * cluster, VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM, transfer.cuda_graph_replayed)
        if strategy == "one_shot" and ranks == 8 and cluster == 8:
            primitive = hardware.mnnvl_peer_cluster_services
            if primitive is None or hardware.l2_latency_ns is None:
                raise ValueError("H200 one-shot MNNVL requires peer, cluster and local cache services")
            # Each cluster processes an independent row: 8 CTAs x 96 lanes,
            # one 16-byte BF16 pack per lane. Rows can progress concurrently.
            # The collective result needs all seven remote packs. Account for
            # the full network load once, inside the visibility window.
            pack_elements = 8
            add_s = primitive["dependent_fp32_add_ns"] * 1e-9
            l2_s = hardware.l2_latency_ns * 1e-9
            # The marker latency includes one pack. The rest streams over
            # the same receive port; the seven publishers work concurrently.
            peer_s = (primitive["peer_marker_one_way_ns"] * 1e-9
                      + (link_bytes - 16) / hardware.analytical_link_bandwidth_bytes_s("nvlink"))
            input_s = l2_s
            residual_s = l2_s + (pack_elements - 1) * add_s
            if rows == 2:
                # Both endpoints are latest-warp times across all eight ranks.
                # Include workspace clearing and the rank-specialized sentinel
                # loop exactly once. The single-marker proxy serves other grids.
                sentinel_publish_s = primitive["entry_to_publish_ns"] * 1e-9
                peer_s = max(services["nvlink_one_shot"],
                    primitive["entry_to_all_values_ready_ns"] * 1e-9 - sentinel_publish_s)
                # The native instruction sequence consumes its workspace header
                # before issuing the rank activation read. The control's compiled
                # path differs. Preserve each necessary hot-cache return once.
                cycles = primitive["operand_issue_cycles"]
                cycle_s = 1 / hardware.nominal_sm_freq_hz
                native_publish_s = (cycles["publish_outside_waits"] * cycle_s
                    + max(cycles["header_wait"] * cycle_s, l2_s)
                    + max(cycles["activation_wait"] * cycle_s, l2_s))
                input_s = max(native_publish_s, sentinel_publish_s)
                # Includes address generation, BF16 residual, square and FP32
                # accumulation, up to the first block-reduction instruction.
                residual_s = (cycles["residual_outside_wait"] * cycle_s
                              + max(cycles["residual_wait"] * cycle_s, l2_s))
            pipeline = {
                "input_and_workspace_read": input_s,
                "multicast_and_peer_reads": peer_s,
                "rank_sum": max((ranks - 1) * add_s,
                    (ranks - 1) * pack_elements / hardware.nominal_sm_freq_hz),
                # Cache-hot residual read; gamma can overlap the reduction.
                # Each lane forms its sum of squares before the block and
                # cluster sum. Three resident warps use distinct schedulers.
                "residual_and_sum_of_squares": residual_s,
                "block_and_cluster_sum": primitive["cta_and_cluster_sum_ns"] * 1e-9,
            }
            if rows == 2:
                pipeline["rank_sum"] = primitive["eight_rank_packet_sum_ns"] * 1e-9
                pipeline["block_and_cluster_sum"] = primitive["two_row_block_and_cluster_sum_ns"] * 1e-9
                # The normal finite path divides the completed cluster sum, applies
                # rsqrt, scales eight values by gamma, packs BF16, and issues STG.
                pipeline["normalization_and_output_issue"] = primitive["output_issue_cycles"] / hardware.nominal_sm_freq_hz
                # waitAndUpdate observes a satisfied block counter at this point.
                # Its final reads and flag updates still execute on the retiring CTA.
                pipeline["ready_epoch_update"] = primitive["ready_epoch_update_ns"] * 1e-9
            services["one_shot_device_pipeline"] = sum(pipeline.values())
        if strategy == "two_shot":
            # The reducer always uses 128 threads, i.e. six CTAs per
            # 6144-wide row. Its PDL trigger permits the norm launch
            # before the reducer finishes, so the floors compete.
            services["two_shot_reducer_device_span_floor"] = small_kernel_span_floor_s(
                hardware, rows * 6, VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM, False)
    critical = max(services, key=services.__getitem__)
    duration = services[critical]
    path = tuple(pipeline) if critical == "one_shot_device_pipeline" else (critical,)
    coverage = (("cache_hot_inputs_and_concurrent_row_clusters",
                 "two_cluster_native_sentinel_exchange_and_previous_workspace_clear"
                    if rows == 2 else "peer_marker_symmetric_half_roundtrip_and_peak_streaming_rate",
                 "output_store_completion_and_pdl_overlap_unpriced" if rows == 2 else
                 "epoch_retirement_final_scaling_and_pdl_overlap_unpriced")
                if pipeline else ("packed_reduction_and_norm_arithmetic_and_staging_unpriced",
                                  "rank_readiness_flag_polling_workspace_retirement_and_pdl_overlap_unpriced"))
    diagnostics = PredictionDiagnostics(compute_time_s={}, memory=(), memory_access_classes=(),
        memory_arbitration=(), pipeline=None, critical_path=path, support_level="partial",
        limitations=("mnnvl_fused_norm_payload_and_minimum_local_tensor_capacity_lower_bound",
            ("graph_memory_touching_launch_span_floor" if transfer.cuda_graph_replayed else "eager_memory_touching_launch_span_floor")
            if include_device_span else "device_launch_span_unpriced",
            *coverage))
    return KernelCost(duration, {"communication": duration}, 0.0, "communication",
        {**services, **pipeline}, diagnostics=diagnostics)


def _vllm_torch_symm_mem_allreduce_bound(transfer, hardware):
    """Roofline of copy-in, torch multimem sum and copy-out in stream order."""
    payload = transfer.bytes
    copy = KernelSpec(KernelType.MEMCPY, hardware.hardware_id, transfer=PhysicalTransferConfig(
        algorithm="stream_copy", bytes=payload, direction="d2d", link="dram"))
    copy_s = predict(copy, hardware, "operator_roofline").t_total_s
    # Torch CUDASymmetricMemoryOps.cu uses multimem.ld_reduce followed by a
    # multicast store on one segment per rank. Width 6144 BF16 makes each
    # segment an equal number of fully aligned vectors at TP4 or TP8.
    # A rank sends its original segments to the other segment owners plus
    # one multicast injection for the result it owns, one payload in all.
    link_s = payload / hardware.analytical_link_bandwidth_bytes_s("nvlink")
    phases = {"symmetric_buffer_copy_in": copy_s,
        "nvlink_torch_multimem": link_s, "symmetric_buffer_copy_out": copy_s}
    duration = sum(phases.values())
    diagnostics = PredictionDiagnostics(compute_time_s={}, memory=(), memory_access_classes=(),
        memory_arbitration=(), pipeline=None, critical_path=tuple(phases), support_level="partial",
        limitations=("torch_multimem_staging_and_NVLink_payload_capacity_lower_bound",
            "symmetric_memory_signal_barriers_rank_readiness_and_launch_unpriced"))
    return KernelCost(duration, {"communication": duration}, 0.0, "communication", phases,
        diagnostics=diagnostics)


def is_specification_transfer(transfer):
    """A homogeneous ring, direct pairwise collective or point-to-point payload."""
    if (transfer.backend != "communication_roofline"
            or transfer.link not in ("nvlink", "infiniband", "metaxlink", "hccs")
            or transfer.destination_hardware_id is not None and transfer.operation != "send_recv"
            or transfer.traffic_matrix_bytes or transfer.implementation is not None):
        return False
    return ((transfer.algorithm == "ring" and transfer.operation in ("all_gather", "all_reduce")
             and transfer.bytes_semantics == "per_rank_input")
            or (transfer.algorithm == "pairwise" and transfer.operation in (
                "all_gatherv", "reduce_scatterv", "all_to_all"))
            or (transfer.algorithm == transfer.operation == "send_recv"
                and transfer.bytes_semantics == "payload"))


def validate_roce_paths(operation, ports):
    """Check endpoint reachability in ring order or the direct peer group."""
    if operation in ("all_reduce", "all_gather"):
        if any(nic == ports[(i + 1) % len(ports)] for i, nic in enumerate(ports)):
            raise NotImplementedError("RoCE ring includes an unknown same-NIC local transfer path")
    elif operation in ("send_recv", "all_to_all", "all_gatherv", "reduce_scatterv"):
        if len(set(ports)) != len(ports):
            raise NotImplementedError("RoCE transfer includes an unknown same-NIC local transfer path")
    else:
        raise ValueError(f"unknown analytical RoCE operation {operation!r}")


def validate_analytical_collective(transfer, hardware, *, include_backend_service):
    """Check the route and endpoint placement before pricing any traffic."""
    transfer.validate_scale_up(hardware)
    if transfer.scale_up is not None and include_backend_service:
        raise NotImplementedError("explicit scale_up requires an explicit communication model")
    if transfer.port_bandwidth_bytes_s is not None:
        if include_backend_service:
            raise NotImplementedError("deployment port rates currently support analytical Roofline only")
        return
    if transfer.implementation == VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM and (
            not hardware.supports_source_contract(VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM)
            or hardware.roofline_only):
        raise ValueError("vLLM MNNVL fused norm requires the native H200 profile")
    if transfer.implementation == VLLM_TORCH_SYMM_MEM_ALLREDUCE and (
            not hardware.supports_source_contract(VLLM_TORCH_SYMM_MEM_ALLREDUCE)
            or hardware.roofline_only):
        raise ValueError("vLLM Torch symmetric memory requires the native H200 profile")
    if (transfer.implementation == "vllm_pynccl_ep_hidden_graph"
            and not hardware.supports_source_contract("vllm_pynccl_ep_hidden_graph")):
        raise ValueError("vLLM PyNccl EP graph service applies only to H200")
    if (include_backend_service and transfer.implementation in DECLARED_TP_RING_DTYPES
            and not hardware.supports_source_contract("declared_synchronous_nvlink_tp_ring")):
        raise NotImplementedError("typed TP ring requires the declared synchronous NVLink ring profile")
    if transfer.traffic_matrix_bytes and not hardware.roofline_only:
        raise NotImplementedError("direct-switch traffic requires its declared aggregate hardware profile")
    if transfer.destination_hardware_id is not None:
        if transfer.participant_nic_ids and transfer.destination_hardware_id != hardware.hardware_id:
            raise NotImplementedError("node-port transport needs a separate receiver-port bound for heterogeneous hardware")
        return
    if transfer.link == "roce":
        if not hardware.roofline_only or "roce_devices_per_nic" not in hardware.interconnect:
            raise NotImplementedError("RoCE requires a declared aggregate NIC model")
        loads = Counter(transfer.participant_nic_ids)
        if max(loads.values()) > hardware.interconnect["roce_devices_per_nic"]:
            raise ValueError("RoCE NIC placement exceeds declared devices per NIC")
        if transfer.traffic_matrix_bytes:
            # The explicit matrix already routes all nonlocal bytes via the switch.
            return
        ports = transfer.participant_nic_ids
        if transfer.ring_order:
            nic_by_rank = dict(zip(transfer.participants, ports, strict=True))
            ports = tuple(nic_by_rank[rank] for rank in transfer.ring_order)
        validate_roce_paths(transfer.operation, ports)


class CommunicationPredictor(KernelPredictor):
    kind = KernelType.COMMUNICATION

    def _analytical_roofline(self, kernel: KernelSpec, hardware, *, include_backend_service):
        transfer = kernel.transfer
        validate_analytical_collective(transfer, hardware, include_backend_service=include_backend_service)
        if transfer.port_bandwidth_bytes_s is not None and not transfer.collective_node_ids:
            service_ns = transfer.bytes / transfer.port_bandwidth_bytes_s * 1e9
            if transfer.port_latency_ns is not None:
                service_ns += transfer.port_latency_ns
            return prediction_from_ns(service_ns, "communication")
        if transfer.implementation == VLLM_MNNVL_LAMPORT:
            return _vllm_mnnvl_lamport_link_bound(transfer, hardware)
        if transfer.implementation == VLLM_MNNVL_FUSED_ALLREDUCE_RMSNORM:
            return _vllm_mnnvl_fused_norm_bound(transfer, hardware,
                include_device_span=include_backend_service)
        if transfer.implementation == VLLM_TORCH_SYMM_MEM_ALLREDUCE:
            return _vllm_torch_symm_mem_allreduce_bound(transfer, hardware)
        if include_backend_service and transfer.implementation in DECLARED_TP_RING_DTYPES:
            return _declared_tp_ring(kernel, hardware)
        if transfer.traffic_matrix_bytes:
            work = direct_switch_collective_logical_work(kernel)
            if not include_backend_service or transfer.link in ("fpga-intra-card", "hsl"):
                # The bandwidth bound omits unmeasured startup.
                startup_ns = 0
            else:
                startup_ns = hardware.interconnect["roce_collective_startup_ns"]
            if (isinstance(startup_ns, bool) or not isinstance(startup_ns, (int, float))
                    or not math.isfinite(startup_ns) or startup_ns < 0):
                raise ValueError("direct-switch collective requires an explicit nonnegative startup latency")
            bandwidth = (transfer.scale_up.bandwidth_bytes_s if transfer.scale_up is not None
                         else hardware.analytical_link_bandwidth_bytes_s(transfer.link))
            if transfer.scale_up is not None and transfer.scale_up.latency_ns is not None:
                startup_ns += transfer.scale_up.latency_ns
            duration_s = startup_ns / 1e9 + work["max_nic_load_bytes"] / bandwidth
            if transfer.link == "fpga-intra-card":
                diagnostics = PredictionDiagnostics(
                    compute_time_s={"direct_switch_collective": duration_s},
                    memory=(), memory_access_classes=(), memory_arbitration=(),
                    pipeline=None, critical_path=(), support_level="partial",
                    limitations=("fpga_intra_card_startup_unbound_omitted_bandwidth_lower_bound",))
                return KernelCost(t_total_s=duration_s,
                    t_per_group={"direct_switch_collective": duration_s},
                    t_launch_s=0.0, bottleneck_group="direct_switch_collective",
                    t_per_resource={"direct_switch_collective": duration_s},
                    diagnostics=diagnostics)
            return prediction_from_ns(startup_ns + work["max_nic_load_bytes"] / bandwidth * 1e9,
                "direct_switch_collective")
        from astermind.engine.compute.uni3sim.src.kernel.memory_communication import has_communication_source
        if hardware.is_specification_projection and is_specification_transfer(transfer):
            payload, ranks = transfer.bytes, len(transfer.participants)
        elif has_communication_source(kernel):
            from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import communication_prediction_work
            payload, ranks, operation = communication_prediction_work(kernel, hardware)
            if operation != transfer.operation:
                raise ValueError("collective source operation does not match the call")
        else:
            # Fused residual/RMSNorm has extra operands and remains outside
            # this source domain; preserve its existing support.
            payload, ranks = transfer.bytes, len(transfer.participants)
        if transfer.scale_up is not None:
            fabric = transfer.scale_up
            local = max(collective_endpoint_bytes(transfer, remote=False).values())
            local_ns = local / fabric.bandwidth_bytes_s * 1e9
            if local and fabric.latency_ns is not None:
                local_ns += fabric.latency_ns
            if not transfer.collective_node_ids:
                return prediction_from_ns(local_ns, "communication")
        bandwidth = (transfer.port_bandwidth_bytes_s if transfer.port_bandwidth_bytes_s is not None
                     else hardware.collective_bandwidth_bytes_s(transfer))
        if transfer.collective_node_ids:
            if payload != transfer.bytes or ranks != len(transfer.participants):
                raise ValueError("multi-host collective payload disagrees with the declared endpoints")
            remote = max(collective_endpoint_bytes(transfer).values())
            remote_ns = 1e9 * (remote / bandwidth)
            if remote and transfer.port_latency_ns is not None:
                remote_ns += transfer.port_latency_ns
            if transfer.scale_up is None:
                local = max(collective_endpoint_bytes(transfer, remote=False).values())
                local_ns = 0.0
                if local:
                    scale_up = hardware.analytical_link_bandwidth_bytes_s(hardware.intra_node_rank_link(hardware.hardware_id))
                    local_ns = 1e9 * (local / scale_up)
            return prediction_from_ns(max(remote_ns, local_ns), "communication")
        if transfer.destination_hardware_id is not None:
            pcie = hardware.interconnect["pcie_bw_bytes_s"]
            if pcie is None:
                raise ValueError("bilateral transport requires sender PCIe bandwidth")
            # Streaming GPUDirect path: HBM read -> PCIe -> network ->
            # receiver PCIe -> HBM write. Stages pipeline; do not add the
            # same payload's bandwidth service six times. Startup is unbound,
            # so this backend deliberately reports a bandwidth lower bound.
            sender = min(pcie, hardware.resource_by_role("dram").capacity)
            # Preserve each resource's byte service, not just the bottleneck
            # duration. Serving can share the aggregate fabric while every
            # physical GPU retains its independent endpoint constraint.
            if transfer.participant_nic_ids:
                services = dict(zip(NODE_BANDWIDTH_ROLES, (payload / sender,
                    payload / transfer.destination_bandwidth_bytes_s,
                    payload / bandwidth, payload / bandwidth), strict=True))
            else:
                services = dict(zip(BILATERAL_BANDWIDTH_ROLES, (
                    payload / sender, payload / transfer.destination_bandwidth_bytes_s,
                    payload / bandwidth), strict=True))
            duration = max(services.values())
            return KernelCost(duration, {"communication": duration}, 0.0,
                "communication", services)
        if transfer.operation == "all_reduce":
            network_bytes = (
                2.0 * (ranks - 1) / ranks * payload)
        elif transfer.operation == "all_gather":
            network_bytes = (ranks - 1) * payload
        elif transfer.operation in ("all_gatherv", "reduce_scatterv"):
            # Explicit direct pairwise broadcast/reduce scenario. Each root
            # sends its segment to N-1 peers (or receives N-1 contributions).
            # Full-duplex endpoint load is the maximum TX or RX byte demand;
            # no equal-size padding or all-reduce/broadcast phase is invented.
            sizes = transfer.partition_bytes
            network_bytes = max((ranks - 1) * max(sizes), payload - min(sizes))
        elif transfer.operation == "send_recv":
            network_bytes = payload
        elif transfer.operation == "all_to_all":
            network_bytes = (
                (ranks - 1) / ranks * payload)
        else:
            raise ValueError(
                f"unknown COMMUNICATION operation: {transfer.operation!r}")
        data_ns = network_bytes / bandwidth * 1e9
        if transfer.link == "roce":
            # A full-duplex NIC has independent TX/RX capacity. Each ring
            # participant sends and receives the same logical byte volume;
            # max NIC load, rather than rank count or switch port count,
            # sets the bandwidth term. IDs describe physical placement.
            loads = Counter(transfer.participant_nic_ids)
            network_ns = data_ns * max(loads.values())
            signal_ns = hardware.interconnect["roce_signal_latency_ns"]
            if include_backend_service and signal_ns is not None:
                # One-way propagation per dependent algorithm round. Startup
                # and staging DDR are distinct services, not included here.
                if transfer.operation == "all_reduce":
                    rounds = 2 * (ranks - 1)
                elif transfer.operation in ("all_gather", "all_to_all"):
                    rounds = ranks - 1
                else:
                    rounds = 1
                network_ns += rounds * signal_ns
            return prediction_from_ns(network_ns, "communication")
        if not include_backend_service:
            # The declared collective algorithm supplies the endpoint bytes.
            # Fixed graph service and software startup belong to Midlayer.
            return prediction_from_ns(data_ns, "communication")
        if transfer.implementation == "vllm_pynccl_ep_hidden_graph":
            collective_ns = hardware.vllm_pynccl_ep_hidden_graph_floor_ns(
                transfer.operation, transfer.partition_bytes)
            # The measured graph-node service contains both wire traffic and
            # execution overhead. Keep its floor and the wire lower bound in
            # parallel rather than charging that traffic a second time.
            services = {"nvlink_payload": data_ns / 1e9,
                        "pynccl_graph_node": collective_ns / 1e9}
            critical = max(services, key=services.__getitem__)
            duration = services[critical]
            diagnostics = PredictionDiagnostics(
                compute_time_s={}, memory=(), memory_access_classes=(), memory_arbitration=(),
                pipeline=None, critical_path=(critical,), support_level="partial",
                limitations=(
                    "standalone_uniform_hidden_graph_node_floor",
                    "grouped_routing_metadata_and_serving_synchronization_unmeasured"))
            return KernelCost(duration, {"communication": duration}, 0.0, "communication",
                services, diagnostics=diagnostics)
        if (transfer.implementation
                == "sglang_flashinfer_allreduce_residual_rmsnorm"):
            # One fused kernel: all-reduce, residual add and RMSNorm.
            service_ns = hardware.sglang_flashinfer_allreduce_fusion_ns(
                ranks, payload)
            return prediction_from_ns(
                max(service_ns, data_ns), "communication")
        if transfer.implementation == "sglang_custom_all_reduce_v2":
            # SGLang CustomAllReduceV2 below its max size; above it SGLang
            # falls back to NCCL, priced by the bandwidth term.
            service_ns = hardware.sglang_custom_all_reduce_service_ns(
                ranks, payload)
            if service_ns is not None:
                return prediction_from_ns(
                    max(service_ns, data_ns), "communication")
            return prediction_from_ns(data_ns, "communication")
        if (transfer.implementation is None and transfer.operation == "all_reduce"
                and transfer.link == "nvlink"):
            # Pinned vLLM runs small NVLink all-reduces through its IPC
            # custom kernel; its measured service includes the cross-rank
            # synchronisation that a bandwidth-only term omits.
            service_ns = hardware.custom_all_reduce_service_ns(
                ranks, payload)
            if service_ns is not None:
                return prediction_from_ns(
                    max(service_ns, data_ns), "communication")
        return prediction_from_ns(data_ns, "communication")

    def _predict_selected_backend(self, kernel: KernelSpec, hardware, *, include_backend_service):
        backend = kernel.transfer.backend
        if backend == "communication_roofline":
            return self._analytical_roofline(kernel, hardware, include_backend_service=include_backend_service)
        elif backend == "protobridge_surrogate":
            from astermind.engine.compute.uni3sim.src.kernel.predictors.protobridge.adapter import predict_protobridge
            return predict_protobridge(kernel, hardware)
        else:
            raise ValueError(
                f"unknown COMMUNICATION backend: {backend!r}")

    def two_step(self, kernel: KernelSpec, hardware):
        if kernel.transfer.communication == "communication_roofline":
            return self.operator_roofline(kernel, hardware)
        result = self._predict_selected_backend(kernel, hardware, include_backend_service=True)
        transfer = kernel.transfer
        if (transfer.backend != "communication_roofline" or transfer.operation != "send_recv"
                or transfer.link not in ("nvlink", "infiniband")
                or not hardware.supports_source_contract("declared_streaming_send_recv_endpoint_memory")):
            return result
        from dataclasses import replace
        if transfer.destination_hardware_id is not None:
            # Use the existing bilateral resource names and bandwidth sharing.
            # This choice is explicit in the deployment's endpoint path.
            resources = result.t_per_resource
            scope = "declared_GPUDirect_endpoint_PCIe_bandwidth_and_fabric_projection"
        else:
            # Unknown NIC/PCIe placement: endpoint work here is limited to
            # visible GPU loads and stores. Neither remote endpoint shares
            # the other GPU's memory controller. The link streams concurrently.
            resources = {"payload_link": result.t_total_s}
            for direction, label in (("read", "sender_memory"), ("write", "receiver_memory")):
                rate = hardware.dram_capacity_for_access(direction, active_units=hardware.num_compute_units,
                    sm_freq_hz=hardware.nominal_sm_freq_hz, dram_freq_hz=hardware.nominal_dram_freq_hz)
                resources[label] = transfer.bytes / rate
            scope = ("declared_NVLink_fabric_aggregate_port_reference" if transfer.link == "nvlink"
                else "declared_InfiniBand_line_rate_NIC_PCIe_placement_unbound")
        critical = max(resources, key=resources.__getitem__)
        duration = resources[critical]
        diagnostics = PredictionDiagnostics(compute_time_s={}, memory=(), memory_access_classes=(),
            memory_arbitration=(), pipeline=None, critical_path=(critical,), support_level="partial",
            limitations=(scope, "native_send_recv_protocol_launch_channels_and_signal_latency_unbound"))
        return replace(result, t_total_s=duration, t_per_group={"communication": duration},
            t_per_resource=resources, diagnostics=diagnostics)

    def operator_roofline(self, kernel: KernelSpec, hardware):
        return self._predict_selected_backend(kernel, hardware, include_backend_service=False)
