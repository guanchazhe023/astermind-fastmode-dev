"""Placement for V4.1 GPU prefill and GPU decode with routed experts on FPGA."""

from collections import defaultdict
from itertools import zip_longest

from astermind.engine.compute.uni3sim.src.kernel.predictors.communication import validate_roce_paths
from astermind.engine.compute.uni3sim.src.serving.kv_cache.model_residency import dsv41_routed_weight_bytes
from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_config import ParallelConfig
from .deployment_config import CollectiveConfig, DeploymentConfig, RouteConfig, WorkerPoolConfig, validate_joint_network
from .deployment_plan import build_deployment_plan


def v41_device_placement(model, gpu, fpga, *, prefill_tp, decode_dp, fpga_cards):
    """Pack consecutive ranks onto each physical NIC up to its declared limit."""
    if any(type(n) is not int or n < 1 for n in (prefill_tp, decode_dp, fpga_cards)):
        raise ValueError("prefill TP, decode DP and FPGA card count must be positive integers")

    validate_joint_network(gpu, fpga)

    def ports(hardware, ranks, prefix):
        sharing = hardware.interconnect["roce_devices_per_nic"]
        return tuple(f"{prefix}-nic:{rank // sharing}" for rank in range(ranks))

    return build_v41_deployment(model, gpu, fpga,
        prefill_nics=ports(gpu, prefill_tp, "prefill-gpu"),
        decode_nics=ports(gpu, decode_dp, "gpu"),
        expert_nics=ports(fpga, fpga_cards * fpga.fpga_execution["chips_per_card"], "fpga"))


def prefill_ring(pool):
    """Visit one rank per NIC before reusing a port. Same-port hops are unknown."""
    by_port = defaultdict(list)
    for rank, port in pool.nic_placement:
        by_port[port].append(rank)
    # A single shared pair needs a different neighbour on each side of
    # its second rank. With multiple pairs, round robin already does this.
    groups = sorted(by_port.values(), key=len, reverse=True)
    if len(groups) >= 3 and len(groups[0]) == 2 and len(groups[1]) == 1:
        groups[0], groups[1] = groups[1], groups[0]
    ring = tuple(r for group in zip_longest(*groups) for r in group if r is not None)
    if len(ring) > 1:
        validate_roce_paths("all_reduce", pool.nic_ids_for_ranks(ring))
    return ring


def build_v41_deployment(model, gpu, fpga, *, prefill_nics, decode_nics, expert_nics):
    """Each ordered placement binds one physical NIC to every worker rank.

    Prompt rows are replicated over a tensor group. Each decoder is an
    independent TP1 lane. Sparse all-to-all traffic is expanded into the
    actual directed, per-microbatch messages to and from the EP owners.
    """
    if (model.model_type != "deepseek_v41" or model.is_dspark_draft
            or model.compute_dtype != "bf16" or model.weight_dtype != "fp8"
            or model.expert_dtype != "fp4" or model.num_experts_per_tok != 6
            or (model.num_experts, model.hidden_size, model.moe_intermediate_size) != (384, 5120, 2304)):
        raise ValueError("requires the V4.1 Flash BF16/MXFP8/MXFP4 top-6 target")
    if (not gpu.supports_source_contract("v41_roce_host_engram_gpu") or not gpu.gpu_vector_memory_only
            or not fpga.supports_source_contract("programmed_mxfp4_fp8_expert_service")):
        raise ValueError("requires the explicit memory-only vector GPU and programmed MXFP4/FP8 expert service")
    validate_joint_network(gpu, fpga)
    if not fpga.fpga_execution["receive_compute_send_overlap"]:
        raise NotImplementedError("expert transfer requires independent staging and equal RoCE endpoint rates")
    gpu.analytical_link_bandwidth_bytes_s("pcie")
    if any(not isinstance(ids, tuple) or not ids or any(not isinstance(nic, str) for nic in ids)
           for ids in (prefill_nics, decode_nics, expert_nics)):
        raise ValueError("provide a nonempty tuple of physical NIC IDs for each worker pool")
    tp, dp, ep = map(len, (prefill_nics, decode_nics, expert_nics))
    if (tp <= 1 or model.o_groups % tp or model.num_attention_heads % tp or model.vocab_size % tp
            or model.moe_intermediate_size % (32 * tp) or model.v41_semantics.engram_n_heads % tp):
        raise ValueError("prefill requires whole output groups, heads, vocabulary and group32 shards")
    if ep % fpga.fpga_execution["chips_per_card"] or model.num_experts % ep:
        raise ValueError("FPGA placement requires complete cards and equal expert shards")
    # A positive residual here does not certify activation or workspace fit.
    weights = sum(dsv41_routed_weight_bytes(model))
    chip_hbm = fpga.resource_by_role("dram").size_bytes
    if weights // ep > chip_hbm:
        raise ValueError(f"FPGA routed weights need {weights // ep} bytes per chip, HBM has {chip_hbm}")
    if (set(prefill_nics).intersection(decode_nics)
            or set(expert_nics).intersection(prefill_nics + decode_nics)):
        raise ValueError("the three disjoint pools cannot alias a NIC")
    rings = tuple(CollectiveConfig(op, "ring", "roce", "ring", "prefill-ring", "communication_roofline")
                  for op in ("all_reduce", "all_gather"))

    def exchange(name):
        return (CollectiveConfig("all_to_all", "pairwise", "roce", "fully_connected",
                                 name, "communication_roofline"),)

    # Only routed experts move to FPGA. Prefill and the shared expert do not
    # form an Attention/FFN pair. Keep the actual routes on the physical plan.
    def route(source, destination, payload, resource):
        return RouteConfig(source, destination, payload, "send_recv", "roce",
                           resource_id=resource, backend="communication_roofline")

    config = DeploymentConfig("pd_disagg", (
        WorkerPoolConfig("decode_gpu", "decode", gpu.hardware_id,
            parallelism=ParallelConfig(data_parallel_size=dp), rank_nic_ids=decode_nics, fpga_joint=True,
            collectives=exchange("decode-roce")),
        WorkerPoolConfig("experts", "decode_ffn", fpga.hardware_id,
            parallelism=ParallelConfig(data_parallel_size=ep, enable_expert_parallel=True),
            rank_nic_ids=expert_nics, collectives=exchange("expert-roce")),
        WorkerPoolConfig("prefill_gpu", "prefill", gpu.hardware_id,
            parallelism=ParallelConfig(tensor_parallel_size=tp), rank_nic_ids=prefill_nics, fpga_joint=True,
            collectives=rings)), routes=(
        route("prefill_gpu", "decode_gpu", "kv", "prefill-to-decode"),
        route("decode_gpu", "experts", "activation", "expert-transfer"),
        route("experts", "decode_gpu", "activation", "expert-transfer")))
    plan = build_deployment_plan(config, num_layers=model.num_hidden_layers, num_experts=model.num_experts)
    prefill_ring(plan.worker_pools["prefill_gpu"])
    return plan
