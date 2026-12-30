"""Expand replicated Flash decode experts into GPU, RoCE and FPGA calls."""

from collections import Counter
from functools import lru_cache

from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import DTYPE_BYTES, KernelSpec, KernelType, PhysicalTransferConfig
from astermind.engine.compute.uni3sim.src.serving.workload.flash_expert_offload import FlashExpertOffload
from .physical_kernel_plan import KernelCall


def _math(hw, variant, shape, **attributes):
    kind = KernelType.GEMM if variant == "gemm" else KernelType.VECTOR
    return KernelSpec(kind, hw, shape=shape, dtype="bf16", variant=variant, attributes=attributes,
                      execution_support="unsupported", unsupported_reason="launch_selector_unavailable")


@lru_cache(maxsize=256)
def _expert(hw, rows, hidden, inter, limit):
    """One active expert reuses its MXFP4 weights across all its BF16 rows."""
    def matrix(k, n):
        return _math(hw, "gemm", dict(b=1, m=rows, k=k, n=n), weight_dtype="mxfp4",
                     weight_group_size=32, has_bias=False, output_dtype="bf16",
                     mathematical_program="mxfp4_bf16_flops_bytes_v1")

    activation = _math(hw, "silu", dict(element_count=rows*inter, tok=rows, intermediate=inter),
                       swiglu_limit=limit)
    return matrix(hidden, 2*inter), activation, matrix(inter, hidden)


@lru_cache(maxsize=512)
def _gather(hw, rows, hidden, indexed):
    attrs = dict(gather_factor=1, index_count=rows if indexed else 0, index_bytes=4,
                 scattered=indexed, materialized_output=True)
    if indexed:
        attrs["mathematical_program"] = "materialized_bf16_gather_bytes_v1"
    return _math(hw, "gather", dict(element_count=rows*hidden, rows=rows, hidden=hidden), **attrs)


@lru_cache(maxsize=512)
def _staging(hw, payload, direction):
    transfer = PhysicalTransferConfig(algorithm="fpga_staging", bytes=payload, direction=direction, link="ddr")
    return KernelSpec(KernelType.MEMCPY, hw, transfer=transfer)


@lru_cache(maxsize=2048)
def flash_unicast(hw, payload, src, dst, resource, link, *, ports=(), rate=None, scale_up=None):
    # The transfer reserves bandwidth only. The receiver's dependency
    # carries propagation, allowing the next payload onto the same port.
    transfer = PhysicalTransferConfig(algorithm="send_recv", operation="send_recv", bytes=payload,
        direction="point_to_point", link=link, topology="point_to_point", participants=(src, dst),
        source_rank=src, destination_rank=dst, bytes_semantics="payload", backend="communication_roofline",
        resource_id=resource, participant_nic_ids=ports, port_bandwidth_bytes_s=rate, scale_up=scale_up)
    return KernelSpec(KernelType.COMMUNICATION, hw, transfer=transfer)


def lower_flash_experts(offload, spec, *, prefix, parents, first_fpga_rank):
    """Replace one D routed call, leaving the EP reduction to its caller.

    Each active group owns one message in each direction. Only immutable
    KernelSpecs may be reused. Every physical call has its own dependencies.
    """
    if not isinstance(offload, FlashExpertOffload) or not isinstance(prefix, str) or not prefix:
        raise ValueError("expected a Flash expert placement and a nonempty call prefix")
    model = offload.model
    gpu, fpga = offload.gpu.hardware_id, offload.fpga.hardware_id
    hidden, inter = model.hidden_size, model.moe_intermediate_size
    if (not isinstance(spec, KernelSpec) or spec.hardware_id != gpu or spec.kind is not KernelType.FUSED_MOE
            or spec.variant != "routed_experts" or spec.dtype != "bf16"
            or spec.attributes["mathematical_program"] != "dsv4_mxfp4_w4a16_swiglu_v1"
            or spec.attributes["expert_parallel_size"] != 1
            or (spec.shape["experts"], spec.shape["hidden"], spec.shape["intermediate"], spec.shape["topk"])
               != (model.num_experts, hidden, inter, model.num_experts_per_tok)):
        raise ValueError("offload requires the complete unsharded Flash expert call")
    counts, tokens = spec.attributes["tokens_per_expert"], spec.shape["tokens"]
    if (len(counts) != model.num_experts or sum(counts) != tokens * model.num_experts_per_tok
            or any(type(n) is not int or not 0 <= n <= tokens for n in counts)):
        raise ValueError("invalid Flash expert assignments")

    n_gpu = len(offload.network.rank_nic_ids)
    if type(first_fpga_rank) is not int or first_fpga_rank < n_gpu:
        raise ValueError("FPGA ranks must follow all GPU ranks")
    lag = offload.network.latency_ns * 1e-9
    row_bytes = hidden * DTYPE_BYTES[spec.dtype]
    calls, propagation = [], {}

    def add(name, program, rank, dependencies):
        pool = "decode" if rank < n_gpu else "experts"
        resource = ("compute" if program.transfer is None else
                    program.transfer.link if program.kind is KernelType.MEMCPY else program.transfer.resource_id)
        ident = f"{prefix}:{name}"
        calls.append(KernelCall(ident, program, pool, rank, resource, (prefix,), dependencies))
        return ident

    clear = _math(gpu, "elementwise", dict(element_count=tokens*model.num_experts_per_tok*hidden),
                  operation="fill", reads=0, writes=1, source_component="contiguous_zero_fill")
    merge = _math(gpu, "moe_sum", dict(element_count=tokens*hidden, tokens=tokens, hidden=hidden,
                  experts=model.num_experts, intermediate=inter, topk=model.num_experts_per_tok),
                  work_fraction=1.0, routed_weights_dtype="fp32")
    cleared = [add(f"rank-{r}:clear", clear, r, (parents[r],) if len(parents) == n_gpu else parents)
               for r in range(n_gpu)]
    replies = [[] for _ in range(n_gpu)]
    assignments = [0] * n_gpu
    loads, chip_rows = Counter(), Counter()
    input_free, output_free = [()] * offload.chips, [()] * offload.chips
    for chip, group, owned in offload.groups:
        rows = sum(counts[e] for e in owned)
        if not rows:
            continue
        name = f"chip-{chip}:group-{group}:"
        rank, target = offload.dispatchers[chip], first_fpga_rank + chip
        gpu_port, chip_port = offload.network.rank_nic_ids[rank], f"fpga:{chip}"
        payload = rows * row_bytes
        assignments[rank] += rows
        chip_rows[chip] += rows
        loads[gpu_port] += payload
        pack = add(name+"gpu_gather", _gather(gpu, rows, hidden, True), rank, (cleared[rank],))
        send = flash_unicast(gpu, payload, rank, target, "expert_network", "roce",
                             ports=(gpu_port, chip_port), rate=offload.rate)
        dispatch = add(name+"dispatch", send, rank, (pack, *input_free[chip]))
        write = add(name+"network_to_ddr", _staging(fpga, payload, "network_to_ddr"), target, (dispatch,))
        if lag:
            propagation[dispatch, write] = lag
        read = add(name+"ddr_to_buffer", _staging(fpga, payload, "ddr_to_buffer"), target, (write,))
        gather = _gather(fpga, rows, hidden, False)
        ready = add(name+"expert_pack", gather, target, (read,))
        # Reuse the receive slot after its rows have been consumed.
        input_free[chip] = (ready,)
        for expert in owned:
            if counts[expert]:
                specs = _expert(fpga, counts[expert], hidden, inter, model.swiglu_limit)
                for role, kernel in zip(("gate_up", "silu", "down"), specs, strict=True):
                    ready = add(f"{name}expert-{expert}:{role}", kernel, target, (ready,))
        packed = add(name+"return_pack", gather, target, (ready,))
        store = add(name+"hbm_to_ddr", _staging(fpga, payload, "hbm_to_ddr"), target, (packed,))
        # The previous return must leave before this slot can be refilled.
        staged = add(name+"ddr_to_network", _staging(fpga, payload, "ddr_to_network"), target,
                     (store, *output_free[chip]))
        reply = flash_unicast(gpu, payload, target, rank, "expert_network", "roce",
                              ports=(chip_port, gpu_port), rate=offload.rate)
        received = add(name+"return", reply, rank, (staged,))
        output_free[chip] = (received,)
        replies[rank].append(received)

    # Idle ranks still contribute zeros to the caller's EP AllReduce.
    outputs = []
    for rank, incoming in enumerate(replies):
        result = add(f"rank-{rank}:merge", merge, rank, (cleared[rank], *incoming))
        if lag:
            for reply in incoming:
                propagation[reply, result] = lag
        outputs.append(result)
    if sum(assignments) != sum(counts):
        raise ValueError("FPGA partition lost or duplicated assignments")
    meta = dict(assignments_by_rank=assignments, assignments_by_chip=dict(chip_rows),
                messages_per_direction=sum(map(len, replies)), bytes_per_port_per_direction=dict(loads),
                ddr_bytes=4 * sum(loads.values()))
    return calls, tuple(outputs), propagation, meta
