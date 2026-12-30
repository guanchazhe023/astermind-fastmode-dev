"""V4.1 physical plan for GPU prefill and FPGA-assisted decode."""

from collections import Counter
from functools import lru_cache

from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import KernelRequest, select_mxfp8_gemm_specs
from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import DTYPE_BYTES, KernelSpec, KernelType as K, PhysicalTransferConfig
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import validate_joint_network
from astermind.engine.compute.uni3sim.src.serving.deployment.v41_heterogeneous import prefill_ring
from astermind.engine.compute.uni3sim.src.serving.workload.step_operator_graph import OperatorType as Op
from astermind.engine.compute.uni3sim.src.serving.workload.v41_heterogeneous_experts import token_microbatches
from astermind.engine.compute.uni3sim.src.serving.workload.v41_heterogeneous_request import decode_graph, handoff_graph, prefill_graph
from .execution_timeline import build_execution_timeline, with_earliest_ready_resource_order
from .kernel_predict import predict_physical_kernel_plan
from .physical_kernel_plan import KernelCall, PhysicalKernelPlan


def _math(hw, kind, variant, dtype, shape, **attributes):
    return KernelSpec(kind, hw, shape=shape, dtype=dtype, variant=variant, attributes=attributes,
                      execution_support="unsupported", unsupported_reason="launch_selector_unavailable")


def _chip_mlp(hw, rows, hidden, intermediate, limit):
    def quant(width):
        return _math(hw, K.VECTOR, "fp8_group_quant", "bf16",
            dict(element_count=rows*width, rows=rows, columns=width), group_size=128, input_resource="dram")

    def matrix(k, n):
        return _math(hw, K.GEMM, "gemm", "fp8", dict(b=1, m=rows, k=k, n=n),
            weight_dtype="mxfp4", weight_group_size=32, has_bias=False,
            output_dtype="bf16", mathematical_program="mxfp4_fp8_flops_bytes_v1")

    activation = _math(hw, K.VECTOR, "silu", "bf16",
        dict(element_count=rows*intermediate, tok=rows, intermediate=intermediate), swiglu_limit=limit)
    return (quant(hidden), matrix(hidden, 2*intermediate), activation, quant(intermediate), matrix(intermediate, hidden))


def _gpu_spec(gpu, kind, variant, dtype, shape_items, attribute_items):
    shape, attrs = dict(shape_items), dict(attribute_items)
    hw = gpu.hardware_id
    if kind in (Op.LINEAR, Op.LM_HEAD, Op.ROUTER):
        if variant != "gemm" or dtype != "bf16" or set(attrs) != {"weight_dtype", "output_dtype"}:
            raise ValueError("V4.1 projections require explicit BF16 input, weight and output precision")
        weight, output = attrs["weight_dtype"], attrs["output_dtype"]
        if weight == "fp8" and output == "bf16":
            request = KernelRequest(K.GEMM, variant, shape, dtype,
                                    {"weight_dtype": weight, "weight_group_size": 32})
            spec, = select_mxfp8_gemm_specs(request, gpu)
            return spec
        if weight == "bf16" and output == "fp32":
            return _math(hw, K.GEMM, "gemm", dtype, shape, output_dtype=output)
        if weight != "bf16" or output != "bf16":
            raise NotImplementedError("unsupported V4.1 projection precision")
        m, k, n = shape["m"], shape["k"], shape["n"]
        return _math(hw, K.GEMM, "batched_gemm", dtype, shape, batch_layout="strided",
            a_batch_stride_elements=m*k, b_batch_stride_elements=k*n, c_batch_stride_elements=m*n,
            weight_dtype=weight, weight_group_size=0)
    if kind is Op.FUSED_MOE:
        return _math(hw, K.FUSED_MOE, variant, dtype, shape, **attrs,
            local_tokens_per_expert=attrs["tokens_per_expert"], owned_experts=tuple(range(shape["experts"])),
            expert_parallel_size=1, expert_rank=0, routed_weight_dtype="mxfp4", weight_group_size=32,
            expert_weight_tile_rows=None,
            mathematical_program="dsv4_mxfp4_w4a16_swiglu_v1")
    if kind is Op.EAGER_ATTN:
        if variant in ("dsv4_indexer_prefill", "dsv4_indexer_decode"):
            return _math(hw, K.SPARSE_ATTN_INDEXER, variant, dtype, shape, **attrs)
        return _math(hw, K.SPARSE_ATTN, variant, dtype, shape, **attrs,
                     mathematical_program="dsv4_sparse_softmax_flops_bytes_v1")
    if kind is Op.KV_UPDATE:
        if variant == "dsv4_qnorm_rope_kv_insert":
            attrs["mathematical_program"] = "v41_cache_update_v1"
        elif variant == "dsv4_compressed_state_cache":
            attrs["source_component"] = (
                "vllm_0_30_symbolic_v4_compressor"
                if shape["state_bytes"] == 584 else "vllm_0_30_v41_index_k_store")
        return _math(hw, K.KV_CACHE, variant, dtype, shape, **attrs)
    if kind not in (Op.VECTOR, Op.ELEMENTWISE, Op.NORM, Op.ACTIVATION):
        raise NotImplementedError(f"unsupported V4.1 operator {kind!r}")
    if variant in ("mhc_pre", "mhc_post_pre"):
        attrs["mathematical_program"] = "vllm_mhc_wrapper_math_v1"
        attrs["scenario_v41_pre_mix"] = "embedding_identity" if variant == "mhc_pre" else "carried"
    if variant == "mhc_post":
        if set(attrs) != {"collapse"} or type(attrs["collapse"]) is not bool:
            raise ValueError("V4.1 final mHC requires an explicit collapse choice")
        attrs = {"mathematical_program": "v41_hc_weighted_collapse" if attrs["collapse"] else "v41_mhc_stage_v1"}
    if kind is Op.ELEMENTWISE and "source_component" in attrs:
        attrs["mathematical_program"] = "v41_engram_elementwise_v1"
    return _math(hw, K.VECTOR, variant, dtype, shape, **attrs)


def _gather(hw, rows, hidden, indexed, host):
    attrs = dict(gather_factor=1, index_count=rows if indexed else 0, index_bytes=4,
                 scattered=indexed, materialized_output=True)
    if host:
        attrs.update(host)
    elif indexed:
        attrs["mathematical_program"] = "materialized_bf16_gather_bytes_v1"
    return _math(hw, K.VECTOR, "gather", "bf16", dict(element_count=rows*hidden, rows=rows, hidden=hidden), **attrs)


def _transfer(hw, **fields):
    transfer = PhysicalTransferConfig(**fields)
    return KernelSpec(K.MEMCPY if transfer.algorithm == "fpga_staging" else K.COMMUNICATION,
                      hw, transfer=transfer)


def lower_v41_graph(graph, deployment, hardware):
    """Replicate rank-free prompt operands, preserving rank-local data edges.

    Only each TP collective joins all participants. A chip's individual
    expert programs retain their own wave counts and quantization calls.
    Every physical message reserves its real sender TX and receiver RX.
    """
    pools = deployment.worker_pools
    pref, dec, ep = (pools[name] for name in ("prefill_gpu", "decode_gpu", "experts"))
    gpu, fpga = hardware[pref.hardware_id], hardware[ep.hardware_id]
    if (graph.block_repeats or deployment.mode != "pd_disagg" or pref.hardware_id != dec.hardware_id
            or gpu.hardware_id != pref.hardware_id or fpga.hardware_id != ep.hardware_id
            or not gpu.gpu_vector_memory_only):
        raise ValueError("requires an expanded V4.1 PD graph and matching hardware endpoints")
    validate_joint_network(gpu, fpga)
    ports = {rank: nic for pool in pools.values() for rank, nic in pool.nic_placement}
    ring = prefill_ring(pref)
    routes = {(r.source_pool, r.destination_pool, r.payload): r for r in deployment.routes}
    if len(routes) != len(deployment.routes):
        raise ValueError("ambiguous V4.1 cross-pool route")
    # Structural reuse within this invocation only. Current plan pricing owns
    # all durations and keeps a distinct occurrence for every physical call.
    chip_mlp = lru_cache(None)(_chip_mlp)
    gather = lru_cache(None)(_gather)
    gpu_spec = lru_cache(None)(_gpu_spec)
    transfer = lru_cache(None)(_transfer)

    def specs(node, pool):
        a, s, hw = node.attributes, node.shape, pool.hardware_id
        if node.kind is Op.COLLECTIVE:
            if node.rank is not None or a["operation"] not in ("all_reduce", "all_gather"):
                raise ValueError("expected one ring operation spanning all prompt shards")
            config = pref.collective_for(a["operation"], participants=ring)
            yield transfer(hw, algorithm=config.algorithm, link=config.link, topology=config.topology,
                direction="collective", participants=pref.ranks, bytes=s["elements"] * DTYPE_BYTES[node.dtype],
                operation=config.operation, bytes_semantics="per_rank_input", backend=config.backend,
                resource_id=config.resource_id, participant_nic_ids=pref.nic_ids_for_ranks(pref.ranks),
                ring_order=ring, reduction="sum" if config.operation == "all_reduce" else None)
        elif node.kind in (Op.P2P, Op.PD_KV_TRANSFER):
            src, dst = a["source_rank"], a["destination_rank"]
            if node.kind is Op.P2P:
                if pool is not ep or not ((src in dec.ranks and dst == node.rank)
                        or (src == node.rank and dst in dec.ranks)):
                    raise ValueError("expert transfer needs the owning chip and one decode GPU")
                payload = s["rows"] * s["hidden"] * DTYPE_BYTES[node.dtype]
                source, destination = (dec, ep) if src in dec.ranks else (ep, dec)
                route = routes[source.name, destination.name, "activation"]
            else:
                if pool is not dec or src != pref.ranks[0] or dst != node.rank:
                    raise ValueError("PD must connect the prompt replica to its decode lane")
                payload = s["bytes"]
                route = routes[pref.name, dec.name, "kv"]
            config = deployment.route_for_pair(route, src, dst)
            yield transfer(hw, algorithm=config.algorithm, bytes=payload, direction="point_to_point",
                link=config.link, topology=config.topology, participants=(src, dst), operation="send_recv",
                bytes_semantics="payload", source_rank=src, destination_rank=dst,
                backend=config.backend, resource_id=config.resource_id, participant_nic_ids=(ports[src], ports[dst]))
        elif node.kind is Op.MEMCPY and pool is ep:
            yield transfer(hw, algorithm="fpga_staging", bytes=s["rows"] * s["hidden"] * DTYPE_BYTES[node.dtype],
                           direction=a["direction"], link="ddr")
        elif node.kind is Op.GATHER:
            if (node.dtype != "bf16" or ("assignments" in a and len(a["assignments"]) != s["rows"])
                    or ("engram_lookup_layout" in a and pool is ep)):
                raise ValueError("packed BF16 rows must agree with the source gather")
            host = tuple(a.items()) if "engram_lookup_layout" in a else ()
            yield gather(hw, s["rows"], s["hidden"], pool is not ep, host)
        elif node.kind is Op.FUSED_MOE and pool is ep:
            owners = ep.parallel_plan.expert_to_shard
            counts = a["expert_rows"]
            if (not counts or len(dict(counts)) != len(counts) or node.dtype != "bf16"
                    or sum(rows for _, rows in counts) != s["rows"]):
                raise ValueError("chip expert rows must match all packed inputs")
            for expert, rows in counts:
                if (type(rows) is not int or rows < 1 or type(expert) is not int
                        or not 0 <= expert < len(owners) or ep.ranks[owners[expert]] != node.rank):
                    raise ValueError("expert does not belong to the declared chip")
                yield from chip_mlp(hw, rows, s["hidden"], s["intermediate"], a["swiglu_limit"])
        elif pool is ep:
            raise NotImplementedError(f"unsupported expert operator {node.kind!r}")
        else:
            if (node.kind is Op.FUSED_MOE and (pool is not pref
                    or a["source_expert_tensor_parallel_size"] != len(pref.ranks))):
                raise ValueError("routed prompt shard must match installed TP")
            yield gpu_spec(gpu, node.kind, node.variant, node.dtype, tuple(s.items()), tuple(a.items()))

    calls, outputs = [], {}
    for name in graph.topological_order():
        node = graph.node(name)
        pool = pools[node.pool_name]
        if (node.rank is None and pool is not pref or node.rank is not None and node.rank not in pool.ranks
                or node.kind is Op.COLLECTIVE and pool is not pref):
            raise ValueError("V4.1 worker placement disagrees with deployment")
        peers = (pool.ranks if node.rank is None and node.kind is not Op.COLLECTIVE
                 else (pool.ranks[0] if node.rank is None else node.rank,))
        terminal = []
        programs = tuple(specs(node, pool))
        for rank in peers:
            parents = tuple(call for pred in graph.predecessors(name)
                for r, call in outputs[pred] if len(peers) == 1 or len(outputs[pred]) == 1 or r == rank)
            for stage, spec in enumerate(programs):
                call_id = f"{name}:rank-{rank}:{stage}"
                resource = ("compute" if spec.transfer is None else
                            spec.transfer.link if spec.kind is K.MEMCPY else spec.transfer.resource_id)
                calls.append(KernelCall(call_id, spec, pool.name, rank, resource, (name,), parents))
                parents = (call_id,)
            terminal.append((rank, call_id))
        outputs[name] = terminal
    return PhysicalKernelPlan(calls)


def execute_v41_graph(graph, deployment, hardware):
    plan = lower_v41_graph(graph, deployment, hardware)
    prices = predict_physical_kernel_plan(plan, hardware, "operator_roofline")
    ordered = with_earliest_ready_resource_order(plan, prices)
    return ordered, build_execution_timeline(ordered, prices)


def estimate_request(model, deployment, hardware, *, concurrency, microbatches, prompt_tokens,
                     output_tokens, round_strata, seed=0):
    """Run complete prompt groups, a PD barrier and each autoregressive round.

    Strata share only a seeded *routing draw*. Every distinct context runs
    through a fresh physical plan and shared resource timeline. The optional
    GPU-only diagnostic is the longest active GPU lane per step, including
    its actual dispatch packs, and is never added to the critical path.
    """
    dims = (concurrency, prompt_tokens, output_tokens, round_strata)
    if (any(type(v) is not int or v < 1 for v in dims) or type(seed) is not int or seed < 0
            or round_strata >= output_tokens or prompt_tokens + output_tokens - 1 > model.max_position_embeddings):
        raise ValueError("invalid request length, concurrency, round strata or seed")
    batches = token_microbatches(concurrency, microbatches)
    pools = deployment.worker_pools
    pref, dec, ep = (pools[name] for name in ("prefill_gpu", "decode_gpu", "experts"))
    gpu, fpga = hardware[dec.hardware_id], hardware[ep.hardware_id]
    rounds = output_tokens - 1
    source = deployment.source
    lanes = tuple(len(range(i, concurrency, len(dec.ranks))) for i in range(min(concurrency, len(dec.ranks))))
    # Decode DP only assigns destinations. It does not split a prompt batch
    # into serial prefill calls or force repeated weight reads.
    graph = prefill_graph(model, source, rows=concurrency, context=prompt_tokens, group=0, seed=seed)
    _, timeline = execute_v41_graph(graph, deployment, hardware)
    prefill_s = timeline.duration_s
    graph = handoff_graph(model, source, lane_rows=lanes, prompt_tokens=prompt_tokens)
    plan, pd = execute_v41_graph(graph, deployment, hardware)
    handoff_bytes = sum(call.kernel_spec.transfer.bytes for call in plan.calls)
    decode_s = gpu_s = 0.
    messages, payloads = Counter(), Counter()
    for stratum in range(round_strata):
        start = stratum * rounds // round_strata
        stop = (stratum + 1) * rounds // round_strata
        for step in range(start, stop):
            graph = decode_graph(model, source, batches=batches, context=prompt_tokens + step + 1,
                                 route_step=(start + stop - 1) // 2, seed=seed)
            plan, timeline = execute_v41_graph(graph, deployment, hardware)
            decode_s += timeline.duration_s
            active = Counter()
            for interval in timeline.intervals:
                if interval.pool_name == dec.name:
                    active[interval.rank] += interval.end_time_s - interval.start_time_s
            gpu_s += max(active.values())
            for call in plan.calls:
                if call.kernel_spec.kind is K.COMMUNICATION:
                    transfer = call.kernel_spec.transfer
                    direction = "dispatch" if transfer.source_rank in dec.ranks else "return"
                    messages[direction] += 1
                    payloads[direction] += transfer.bytes
    routed_bytes = (rounds * concurrency * model.num_hidden_layers * model.num_experts_per_tok
                    * model.hidden_size * DTYPE_BYTES[model.compute_dtype])
    if (messages["dispatch"] != messages["return"]
            or payloads["dispatch"] != routed_bytes or payloads["return"] != routed_bytes):
        raise ValueError("incomplete routed-expert payload coverage")
    total_s = prefill_s + pd.duration_s + decode_s
    return dict(concurrency=concurrency, fpga_cards=len(ep.ranks) // fpga.fpga_execution["chips_per_card"],
        prefill_tp=len(pref.ranks), decode_dp=len(dec.ranks), deployment_id=deployment.deployment_id,
        pcie_generation=gpu.host_pcie_geometry()[0], pcie_lanes=gpu.host_pcie_geometry()[1],
        microbatches=microbatches, microbatches_nonempty=len(batches), seed=seed,
        prompt_tokens_per_request=prompt_tokens, output_tokens_per_request=output_tokens,
        round_strata=round_strata, decode_rounds=rounds, pcie_bytes_s=gpu.analytical_link_bandwidth_bytes_s("pcie"),
        dispatch_messages=messages["dispatch"], return_messages=messages["return"],
        dispatch_bytes=payloads["dispatch"], return_bytes=payloads["return"],
        prefill_s=prefill_s, handoff_bytes=handoff_bytes, pd_s=pd.duration_s, decode_gpu_s=gpu_s,
        decode_s=decode_s, batch_s=total_s, output_tokens_per_s=concurrency * output_tokens / total_s)
