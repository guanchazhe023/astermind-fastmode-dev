"""Explicit per-microbatch decode groups for explicit packed-FP4 switch scenarios.

Source math and cache lifetime owners are the existing complete V4 decoder.
Only linear precision, routed-expert placement and the declared transport
are projected. No prefill, native provider or resident FP8 copy is inferred.
"""
from collections import Counter
from dataclasses import replace
import hashlib
from math import prod
from random import Random

from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_config import CollectiveConfig, DeploymentConfig, WorkerPoolConfig
from astermind.engine.compute.uni3sim.src.serving.deployment.deployment_plan import build_deployment_plan
from astermind.engine.compute.uni3sim.src.serving.parallelism.parallel_config import ParallelConfig
from .traced_flash_gpu_decode import FlashGPUDecode, _requires_ep_coordinator
from .traced_forward import ForwardTrace, ForwardLocalGroup, ForwardCollectiveGroup
from .traced_models import DeepseekV4DecoderLayer
from .traced_operators import (SymbolicEmbedding, SymbolicLinear, SymbolicV4Routing,
    SymbolicSiluAndMul, SymbolicAdd, SymbolicMHC, SymbolicRMSNorm,
    SymbolicLogitsRowSelect, SymbolicGreedy, SymbolicTPLogitsProcessor, SymbolicConcat,
    SymbolicV41HCCollapse, SymbolicV41NgramHash)
from .traced_heterogeneous_moe import DEFAULT_FLASH_FPGA_HARDWARE_ID, _staging
from .step_operator_graph import StepOperatorGraph, OperatorType, OperatorNode, OperatorEdge
from .runtime_inputs import seeded_expert_routes

COMPONENT = "flash_fp4_decode_switch_v1"
PCIE_GPUS = ("nvidia_rtx_pro_5500", "nvidia_rtx_pro_6000")
PCIE_GPU_PORTS = tuple(f"pcie-gpu:{rank}" for rank in range(8))
PCIE_UPLINKS = ("pcie-uplink:0", "pcie-uplink:1")
MTP_SOURCE_COMPONENT = "flash_fp4_decode_switch_mtp_draft_v1"
MTP_VERIFY_COMPONENT = "flash_fp4_decode_switch_mtp_verify_v1"
# User-stated MTP semantics: k extra drafted tokens per cycle, chained
# acceptance with per-position probability p (given all previous accepted),
# at most 1+k (target + accepted) delivered tokens per cycle. Defaults match
# the declared baseline (p=0.7, k=1); both are explicit scenario parameters.
MTP_NUM_SPECULATIVE_TOKENS = 1
MTP_ACCEPT_PROB = 0.7


def mtp_draft_acceptance(root_seed, accept_prob):
    """Seed0-anchored chained-acceptance draw stream per request and cycle.

    Independent of timing, routing draws and every other stream; the draw is
    content-agnostic, so only (mb, request, cycle) and the root seed enter
    the digest. Rejected or tail-padded drafts are never charged as output.
    """
    if type(root_seed) is not int or root_seed < 0:
        raise ValueError("MTP acceptance requires a nonnegative integer root seed")
    if type(accept_prob) is not float or not 0.0 < accept_prob < 1.0:
        raise ValueError("MTP acceptance probability must be a float in (0, 1)")
    return hashlib.sha256(
        f"midlayer:flash_fp4_decode_switch_mtp:acceptance_chained_p{accept_prob}:root:{root_seed}".encode("utf-8")
    ).digest()


def mtp_accepted_drafts(root_seed, microbatch_index, request, cycle, spec_tokens, accept_prob):
    """Chained acceptance draw: how many of the spec_tokens drafts are accepted.

    P(accept exactly j) = p^j * (1-p) for j < k, P(accept all k) = p^k, so
    E[accepted] = p(1-p^k)/(1-p) and per-cycle delivered = 1 + accepted.
    """
    for name, value in (("microbatch_index", microbatch_index), ("request", request),
            ("cycle", cycle), ("spec_tokens", spec_tokens)):
        if type(value) is not int or value < 0:
            raise ValueError(f"MTP acceptance {name} must be a nonnegative integer")
    prefix = mtp_draft_acceptance(root_seed, accept_prob)
    space = 1 << 64
    threshold = int(space * accept_prob)
    accepted = 0
    counter = 0
    while accepted < spec_tokens:
        digest = hashlib.sha256(
            prefix + b":" + str(microbatch_index).encode("ascii") + b":" + str(request).encode("ascii")
            + b":" + str(cycle).encode("ascii") + b":" + str(counter).encode("ascii")).digest()
        counter += 1
        value = int.from_bytes(digest[:8], "big")
        if value < space - space % (1 << 32):
            accepted += 1 if value < threshold else 0
            if value >= threshold:
                break
    return accepted


def _node(trace, name, kind, shape, dtype, variant, attributes):
    pool = "decode_gpu" if trace.rank < trace.scenario_gpu_count else "experts"
    return OperatorNode(trace.unique_name(name), kind, pool, shape, dtype, variant,
        rank=trace.rank, attributes=attributes)


def _matrix(trace, name, x, width, row_counts):
    node = _node(trace, name, OperatorType.LINEAR,
        {"b": 1, "m": x.shape[0], "n": width, "k": x.shape[1]}, "bf16", "gemm",
        {"scenario_matrix_row_counts": row_counts, "weight_dtype": "mxfp4",
            "weight_group_size": 32, "has_bias": False})
    return trace.call(node, (x,), shape=(x.shape[0], width), dtype="bf16")


def _mlp(trace, name, x, width, row_counts, limit):
    up = _matrix(trace, name + ":w13", x, 2 * width, row_counts)
    activated = SymbolicSiluAndMul(trace, name + ":swiglu",
        "decode_gpu" if trace.rank < trace.scenario_gpu_count else "experts", swiglu_limit=limit)(up)
    return _matrix(trace, name + ":w2", activated, x.shape[1], row_counts)


def _gather(trace, name, inputs, rows, hidden, *, controls=()):
    dtype = inputs[0].dtype
    node = _node(trace, name, OperatorType.GATHER,
        {"elements": rows * hidden, "rows": rows, "hidden": hidden}, dtype, "gather",
        {"gather_factor": 1, "index_count": rows if trace.rank < trace.scenario_gpu_count else 0, "index_bytes": 4,
            "scattered": trace.rank < trace.scenario_gpu_count, "materialized_output": True})
    return trace.call(node, inputs, shape=(rows, hidden), dtype=dtype, controls=controls)


def scenario_link(hardware_id, scheme):
    """Select the physical peer path independently of the host interface."""
    if hardware_id not in ("hygon_bw1100", *PCIE_GPUS) or scheme not in ("tp8_ep8", "dp8_ep8", "dp8_fpga"):
        raise ValueError("unsupported Flash deployment")
    if scheme == "dp8_fpga":
        return "roce"
    if hardware_id in PCIE_GPUS:
        return "pcie"
    return "hsl"


def _exchange(traces, tensors, output_rows, traffic, *, name, operation,
        link, extra_attributes=None, output_dtype="bf16"):
    """One whole collective, direct endpoint traffic, no ring or hop costs.

    Returns (received_outputs, collective_node_id). The node is registered
    in the leader trace under its qualified id and in every other
    participant trace under the bare id, so consumers in any trace resolve
    the producer. Input edges always target the qualified id in the
    leader's edge list; cross-trace consumers (TP2 all-reduce -> combine)
    add qualified edges to their own pair leader's edge list.
    """
    leader = traces[0]
    participants = tuple(t.rank for t in traces)
    matrix = tuple(tuple(int(value) for value in row) for row in traffic)
    attributes = {"scenario_collective_operation": operation, "participants": participants,
        "traffic_matrix_bytes": matrix, "bytes": sum(map(sum, matrix)),
        "scenario_compute_endpoint": False, "scenario_collective_link": link}
    if extra_attributes:
        attributes.update(extra_attributes)
    node = _node(leader, name, OperatorType.COLLECTIVE, {}, "bf16", None, attributes)
    identifier = leader.qualify(node.node_id)
    leader._nodes[identifier] = node.with_attributes(node.attributes, node_id=identifier)
    for tensor in tensors:
        trace = tensor.trace
        writer = trace._writers[tensor.view.allocation_id]
        if writer is None:
            raise ValueError("direct collective requires a produced source")
        # Input edges are recorded in the global leader's edge list so the
        # qualified node id and every input writer resolve there.
        leader._edges.append(OperatorEdge(writer, identifier))
        trace._readers[tensor.view.allocation_id].add(identifier)
    outputs = []
    hidden = tensors[0].shape[1]
    for trace, rows in zip(traces, output_rows, strict=True):
        if rows == 0:
            outputs.append(None)
            continue
        output = trace.tensor(name + ":received", (rows, hidden), output_dtype)
        trace._writers[output.view.allocation_id] = identifier
        outputs.append(output)
    # Carry the declared transport link through to lowering: the
    # intra-card TP2 all-reduce bills the dedicated 100Gb/s inter-chip
    # link, never the NIC.
    transport_link = {"link": link} if link != "roce" else {}
    return tuple(outputs), identifier, transport_link


def tp2_attributes(source, *, participants):
    """Placement attributes declaring the TP2xEP32 intra-card geometry."""
    attributes = {
        "scenario_fpga_intra_card_tp2": True,
        "scenario_fpga_cards": source.fpga_cards,
    }
    if participants:
        gpu_count = source.gpu_count
        attributes["scenario_fpga_card_pair"] = tuple(
            (gpu_count + 2 * card, gpu_count + 2 * card + 1)
            for card in range(source.fpga_cards))
    return attributes


def _mlp_tp2_split(trace, name, x, width, row_counts, limit):
    """Intra-card TP2 expert GEMM: half output columns per chip on gate_up,
    half input contraction per chip on down, partial sums all-reduced by the
    caller over the card's dedicated inter-chip link."""
    rows = x.shape[0]
    up = _matrix(trace, name + ":w13", x, width, row_counts)
    activated = SymbolicSiluAndMul(trace, name + ":swiglu",
        "decode_gpu" if trace.rank < trace.scenario_gpu_count else "experts", swiglu_limit=limit)(up)
    down = _matrix(trace, name + ":w2", activated, x.shape[1], row_counts)
    return down


def trace_tensor_alias(tensor, rows):
    """Narrow a gathered lane to one row for the next target embedding."""
    if type(rows) is int:
        if rows < 1:
            raise ValueError("tensor alias requires a positive row count")
        return tensor.view_as_shape(rows)
    if type(rows) is not tuple or any(type(d) is not int or d < 1 for d in rows):
        raise ValueError("tensor alias requires a positive row shape")
    if prod(rows) != prod(tensor.shape):
        raise ValueError("tensor alias must preserve the number of elements")
    return tensor.view_as_shape(rows)

class FlashDecodeScenario(FlashGPUDecode):
    """One real request group; physical resources are shared across groups."""

    def __init__(self, model, *, hardware_id, scheme, microbatch_index=0,
                 initial_context=100000, max_steps=32, root_seed=0, layer_count=None, fpga_cards=16,
                 gpu_count=8, microbatch_size=128, mtp_enabled=False,
                 mtp_spec_tokens=None, mtp_accept_prob=None,
                 fpga_intra_card_tp2=False, fpga_hardware_id=DEFAULT_FLASH_FPGA_HARDWARE_ID):
        if hardware_id not in ("hygon_bw1100", *PCIE_GPUS):
            raise ValueError("FP4 decode requires an explicit supported GPU scenario")
        if scheme not in ("tp8_ep8", "dp8_ep8", "dp8_fpga"):
            raise ValueError("unknown FP4 decode deployment")
        if type(fpga_intra_card_tp2) is not bool:
            raise ValueError("FPGA intra-card TP2 placement flag must be boolean")
        if fpga_intra_card_tp2 and scheme != "dp8_fpga":
            raise ValueError("intra-card TP2 placement requires the dp8_fpga deployment")
        if type(fpga_cards) is not int or fpga_cards not in (16, 32):
            raise ValueError("FPGA cards must be 16 or 32 (two chips per card)")
        if scheme != "dp8_fpga" and fpga_cards != 16:
            raise ValueError("FPGA card override requires dp8_fpga")
        if type(gpu_count) is not int or gpu_count not in (8, 16):
            raise ValueError("GPU count must be 8 or 16")
        if gpu_count != 8 and (scheme != "dp8_fpga" or hardware_id != "nvidia_rtx_pro_5500"):
            raise ValueError("16 GPUs require the declared RTX FPGA direct-switch scenario")
        if type(microbatch_size) is not int or microbatch_size not in (32, 64, 128, 256):
            raise ValueError("microbatch size must be 32, 64, 128 or 256")
        if gpu_count == 8 and microbatch_size != 128:
            raise ValueError("8-GPU compatibility scenarios require microbatch size 128")
        self.gpu_count, self.microbatch_size = gpu_count, microbatch_size
        self.local_rows = microbatch_size // gpu_count
        self.fpga_cards = fpga_cards if scheme == "dp8_fpga" else 0
        self.fpga_chips = fpga_cards * 2 if scheme == "dp8_fpga" else 0
        if type(microbatch_index) is not int or microbatch_index not in (0, 1, 2):
            raise ValueError("microbatch group index must be0,1,2")
        if type(initial_context) is not int or initial_context < 128:
            raise ValueError("decode requires explicit already-prefilled context")
        if type(max_steps) is not int or not 1 <= max_steps <= 128:
            raise ValueError("decode window must contain1..128 actual steps")
        # Explicit MTP acceptance parameters. Chained acceptance: given all
        # previous drafts accepted, each further draft is accepted with the
        # fixed probability p. The single NextN draft layer proposes k
        # tokens per cycle (serial autoregressive iterations of the one
        # draft layer), so at most 1+k tokens are delivered per cycle.
        if not mtp_enabled and (mtp_spec_tokens is not None or mtp_accept_prob is not None):
            raise ValueError("MTP acceptance parameters require an enabled MTP scenario")
        if mtp_spec_tokens is None:
            mtp_spec_tokens = MTP_NUM_SPECULATIVE_TOKENS
        if type(mtp_spec_tokens) is not int or not 1 <= mtp_spec_tokens <= 3:
            raise ValueError("MTP speculative tokens must be an integer in 1..3")
        if mtp_accept_prob is None:
            mtp_accept_prob = MTP_ACCEPT_PROB
        if type(mtp_accept_prob) is not float or not 0.0 < mtp_accept_prob < 1.0:
            raise ValueError("MTP acceptance probability must be a float in (0, 1)")
        self.mtp_spec_tokens = mtp_spec_tokens if mtp_enabled else 0
        self.mtp_accept_prob = mtp_accept_prob if mtp_enabled else None
        stride_span = max_steps * (1 + self.mtp_spec_tokens) if mtp_enabled else max_steps
        if initial_context + stride_span > model.max_position_embeddings:
            raise ValueError("decode exceeds model context limit")
        if (model.model_id, model.num_hidden_layers, model.num_experts) not in (
                ("deepseek-ai/DeepSeek-V4-Flash", 43, 256), ("deepseek-ai/DeepSeek-V4-Pro", 61, 384),
                ("deepseek-ai/DeepSeek-V4.1-Flash", 40, 384)):
            raise ValueError("FP4 scenario requires the unchanged Flash geometry")
        if model.model_type == "deepseek_v41" and (gpu_count != 8 or fpga_cards != 16
                or mtp_enabled or fpga_intra_card_tp2):
            raise ValueError("V4.1 requires the original eight-GPU, MTP-off placement")
        self.model, self.hardware_id, self.scheme = model, hardware_id, scheme
        self.fpga_hardware_id = fpga_hardware_id
        if type(mtp_enabled) is not bool:
            raise ValueError("MTP enablement must be boolean")
        if mtp_enabled:
            if model.mtp_architecture != "deepseek_mtp" or model.num_mtp_layers != 1:
                raise ValueError("MTP decode requires the single NextN draft layer source")
            if model.num_hidden_layers != 61 or model.model_type != "deepseek_v4":
                raise ValueError("MTP decode requires the declared DeepSeek-V4 Pro geometry")
            if scheme != "dp8_fpga" or gpu_count != 16 or hardware_id != "nvidia_rtx_pro_5500" or fpga_cards != 32:
                raise ValueError("MTP decode is restricted to the declared DP16 RTX + 32-card FPGA scenario")
            if model.num_hidden_layers + model.num_mtp_layers > len(model.compress_ratios):
                raise ValueError("MTP draft layer requires its declared compress-ratio slot")
            if model.kernel_compress_ratios[model.num_hidden_layers] != 1:
                raise NotImplementedError("MTP draft layer must map to the SWA-only kernel ratio-1 slot")
        self.mtp_enabled = mtp_enabled
        self.mtp_cycle_index = 0
        self.mtp_delivered = 0
        self.mtp_acceptance = None
        # Verify cycles rebind the cycle0 cache arenas instead of recreating
        # them; _mtp_step builds the per-cycle override before the step.
        self._verify_cache_override = None
        # The declared first input token is delivered by the cycle0 target
        # step, so the first acceptance draw (at the cycle0->1 retire) sees
        # one delivered token per request.
        self.mtp_request_cursors = tuple(1 for _ in range(gpu_count * self.local_rows))
        self.mtp_target_ids = None
        self.mtp_draft_ids = None
        self.mtp_feedback = None
        self.gpu_compute_format = "fp8" if hardware_id == "hygon_bw1100" else "fp4"
        self.gpu_direct_link = scenario_link(hardware_id, scheme)
        self.concurrency, self.microbatch_index = microbatch_size, microbatch_index
        self.initial_context, self.max_steps, self.root_seed = initial_context, max_steps, root_seed
        self.layer_count = model.num_hidden_layers if layer_count is None else layer_count
        if type(self.layer_count) is not int or not 1 <= self.layer_count <= model.num_hidden_layers:
            raise ValueError("invalid target layer count")
        self.step_index, self.pending, self.caches, self.layers = 0, False, None, ()
        # Arena stride covers every per-request accepted draft: per-row
        # arenas must hold up to max_steps tokens each, not just one token
        # per cycle, or verify cycles cannot reuse the cycle0 arenas. The
        # V4 attention owner validates capacity >= sum(kv_lens); with
        # rectangular verify rows that sum is lane_phys * kv_base, so the
        # per-row arena span must be at least max_q * kv_base. The stride
        # is the smallest 128-token multiple covering that span.
        max_q = (1 + self.mtp_spec_tokens) if mtp_enabled else 1
        self.stride = ((max_q * (initial_context + max_steps + 1)) // 128 + 1) * 128
        # Per-request arena span covers the full decode window plus all
        # accepted drafts; distinct requests must never share arena spans.
        self._request_arena_span = self.stride
        tp = scheme == "tp8_ep8"
        self.local_request_ids = tuple(tuple(range(self.microbatch_size)) if tp else tuple(range(rank, self.microbatch_size, self.gpu_count))
            for rank in range(self.gpu_count))
        mesh_link = "hsl" if self.gpu_direct_link == "hsl" else "roce"
        configs = tuple(CollectiveConfig(op, "mesh", mesh_link, "fully_connected", "flash-direct-switch",
            "communication_roofline") for op in ("all_reduce", "all_gather"))
        pools = [WorkerPoolConfig("decode_gpu", "colocated", hardware_id,
            parallelism=(ParallelConfig(tensor_parallel_size=self.gpu_count, enable_expert_parallel=True) if tp
                else ParallelConfig(data_parallel_size=self.gpu_count, enable_expert_parallel=True)),
            ranks=tuple(range(self.gpu_count)), collectives=configs if tp else ())]
        if scheme == "dp8_fpga":
            pools.append(WorkerPoolConfig("experts", "colocated", self.fpga_hardware_id,
                parallelism=ParallelConfig(
                    tensor_parallel_size=(2 if fpga_intra_card_tp2 else 1),
                    data_parallel_size=(self.fpga_cards if fpga_intra_card_tp2 else self.fpga_chips),
                    enable_expert_parallel=True),
                ranks=tuple(range(self.gpu_count, self.gpu_count + self.fpga_chips))))
        self.deployment = build_deployment_plan(DeploymentConfig("colocated", tuple(pools)),
            num_layers=model.num_hidden_layers, num_experts=model.num_experts)
        self.fpga_intra_card_tp2 = fpga_intra_card_tp2 and scheme == "dp8_fpga"
        self.pool = self.deployment.worker_pools["decode_gpu"]
        self.traces = tuple(ForwardTrace(rank=r, namespace=f"flash-fp4:mb-{microbatch_index}:rank-{r}")
            for r in range(self.gpu_count + self.fpga_chips))
        rows = self.microbatch_size if tp else self.local_rows
        for trace in self.traces:
            trace.scenario_gpu_count = self.gpu_count
        self.tokens = tuple(t.tensor("declared-first-input-token", (rows,), "int32") for t in self.traces[:self.gpu_count])
        self.topks = tuple(t.tensor("topk", (rows, model.index_topk), "int32", persistent=True)
            for t in self.traces[:self.gpu_count])
        self.ropes = tuple({kind: t.tensor("rope-" + kind, (self.stride, model.qk_rope_head_dim),
            "fp32", persistent=True) for kind in ("swa", "compressed")} for t in self.traces[:self.gpu_count])
        if model.model_type == "deepseek_v41":
            gpu_traces = self.traces[:gpu_count]
            self.candidates = tuple(t.tensor("candidate-blocks",
                (rows, model.v41_semantics.candidate_topk_blocks), "int32", persistent=True) for t in gpu_traces)
            self.broadcast_weights = tuple(t.module_buffer("layer0.hc-broadcast-weight",
                (model.hc_mult * (model.hc_mult + 2), model.hidden_size), "fp32") for t in gpu_traces)
            self.engram_buffers = tuple({} for _ in gpu_traces)
            self.fpga_engram_tables = self._make_fpga_engram_tables() if scheme == "dp8_fpga" else ()

    def _make_fpga_engram_tables(self):
        source = self.model.v41_semantics
        record_bytes = source.engram_head_dim + source.engram_head_dim // 32
        return tuple(tuple(trace.tensor(f"engram-table-{table}", (rows // self.fpga_chips
            + int(chip < rows % self.fpga_chips), record_bytes), "uint8", persistent=True)
            for chip, trace in enumerate(self.traces[self.gpu_count:]))
            for table, rows in enumerate(source.engram_num_embeddings))

    def _extra_retained_tensors(self):
        if self.model.model_type != "deepseek_v41":
            return ()
        return (*self.candidates, *self.broadcast_weights, *(t for table in self.fpga_engram_tables for t in table),
            *(tensor for buffers in self.engram_buffers
            for table, staging in buffers.values() for tensor in (table, staging) if tensor is not None))

    def step(self):
        if self.pending or (not self.mtp_enabled and self.step_index >= self.max_steps):
            raise ValueError("retire the previous source step before advancing")
        if self.mtp_enabled:
            return self._mtp_step()
        return self._target_decode_step(self.tokens)

    def _mtp_step(self):
        # Cycle0 runs the plain target-only step on the declared first
        # input token plus the first real draft forward; the draft proposal
        # it produces is what cycle1 verifies, so no acceptance can precede
        # an actual draft forward. Later cycles run one draft plus one
        # dual-row target verification step; every retained draft row is
        # verified. Delivery is the explicit seed0-anchored Bernoulli(0.6)
        # stream per (mb, request, cycle); a rejected or tail-padded draft
        # never becomes an output and the next accepted token advances
        # instead.
        cycle = self.mtp_cycle_index
        rows = self.local_rows
        k = self.mtp_spec_tokens
        if cycle == 0:
            tokens = self.tokens
            if tokens is None:
                raise ValueError("MTP cycle0 requires declared first-token lanes")
            graph, state = self._target_decode_step(tokens)
            # First real draft chain: the draft layer autoregressively
            # iterates k times, each iteration consuming the previous
            # iteration's sampled tokens, so the first verify cycle has k
            # actually produced proposals to accept or reject. Retained
            # lanes are the last iteration's outputs.
            hidden = self.model.hidden_size
            verify_hidden = state["mtp_verify_hidden"]
            draft_inputs = []
            for rank, trace in enumerate(self.traces[:self.gpu_count]):
                prefix = f"step-{self.step_index - 1}:mtp-fuse"
                fused = trace.call(_node(trace, prefix + f"-r{rank}", OperatorType.GATHER,
                    {"elements": rows * hidden, "rows": rows, "hidden": hidden},
                    "bf16", "gather", {"gather_factor": 1, "index_count": rows, "index_bytes": 4,
                        "scattered": True, "materialized_output": True}),
                    (verify_hidden[rank],), shape=(rows, hidden), dtype="bf16",
                    controls=(self.tokens[rank],))
                draft_inputs.append(fused)
            draft_states = []
            prev_draft_tokens = self.tokens
            for proposal in range(1, k + 1):
                draft_graph, draft_state = self._mtp_draft_forward(
                    draft_inputs, cycle, proposal, prev_draft_tokens)
                draft_states.append((draft_graph, draft_state))
                if proposal < k:
                    prev_draft_tokens = draft_state["draft_tokens"]
                    draft_inputs = draft_state["verify_inputs"]
            # Retained lanes: k stacked proposal lanes of shape (k, rows);
            # verify row j narrows the whole j-th proposal lane.
            self.mtp_draft_ids = tuple(
                draft_states[0][1]["draft_tokens"][rank].trace.call(_node(
                    draft_states[0][1]["draft_tokens"][rank].trace,
                    f"step-{self.step_index - 1}:mtp:layer-61:draft-chain-retain",
                    OperatorType.GATHER,
                    {"elements": k * rows, "rows": k, "lane_rows": rows, "hidden": 1},
                    "int32", "gather",
                    {"gather_factor": 1, "index_count": k * rows, "index_bytes": 4,
                        "scattered": True, "materialized_output": True}),
                    tuple(s[1]["draft_tokens"][rank] for s in draft_states),
                    shape=(k, rows), dtype="int32")
                for rank in range(self.gpu_count))
            for draft_graph, _ in draft_states:
                draft_graph = StepOperatorGraph(tuple(replace(n, attributes={**n.attributes,
                    "source_component": MTP_SOURCE_COMPONENT}) for n in draft_graph.nodes), draft_graph.edges)
                existing = {n.node_id for n in graph.nodes}
                draft_nodes = tuple(n for n in draft_graph.nodes if n.node_id not in existing)
                final_ids = existing | {n.node_id for n in draft_nodes}
                draft_edges = tuple(e for e in draft_graph.edges
                    if e.source in final_ids and e.destination in final_ids)
                graph = StepOperatorGraph(graph.nodes + draft_nodes, graph.edges + draft_edges)
            graph = StepOperatorGraph(tuple(replace(n, attributes={**n.attributes, "source_component": COMPONENT,
                "scenario_scheme": self.scheme, "scenario_gpu_count": self.gpu_count, "scenario_gpu_hardware_id": self.hardware_id,
                "scenario_gpu_compute_format": self.gpu_compute_format,
                "scenario_gpu_direct_link": self.gpu_direct_link,
                "microbatch_index": self.microbatch_index, "decode_step_index": self.step_index}) for n in graph.nodes), graph.edges)
            self.mtp_delivered = 1
            state = {**state, "q_len": 1, "mtp_cycle_index": cycle, "mtp_draft": True,
                "mtp_verification": False, "mtp_request_q": (1,) * (self.gpu_count * rows),
                "mtp_accepted_draft_rows": 0, "mtp_padded_draft_rows": 0, "mtp_dual_query_rows": 0,
                "mtp_delivered_this_step": 1,
                "mtp_draft_output_rows": sum(s["mtp_draft_output_rows"] for _, s in draft_states)}
            return graph, state
        target_ids = self.mtp_target_ids
        if target_ids is None:
            raise ValueError("MTP cycle requires retained target tokens")
        base_delivered = self.mtp_delivered
        # Independent per-request acceptance stream and per-request output
        # cursors: the seeded Bernoulli draw and the tail bound are both
        # evaluated per request; one request's delivery never advances
        # another request's cursor.
        if self.mtp_acceptance is None:
            raise ValueError("MTP retirement must precede the next verify cycle")
        verify_q = tuple(self.mtp_acceptance)
        k = self.mtp_spec_tokens
        # Physical verify rows stay rectangular for lockstep GPU lanes: when
        # any request accepts at least one draft, every request verifies the
        # full 1+k rows. Rows beyond a request's own accepted count are
        # computed and discarded (real padding/verify cost) and never become
        # accepted output.
        verify_phys = tuple(1 + (k if any(q > 1 for q in verify_q) else 0) for _ in verify_q)
        per_rank_q = tuple(sum(verify_phys[r * rows:(r + 1) * rows]) for r in range(self.gpu_count))
        # Verify steps rebind the persistent per-rank cache arenas at the
        # accepted KV lengths of this cycle's rows. Cycle0's plain target
        # step created them once; verify cycles reuse the same tensors and
        # must not recreate the arenas. The V4 attention owner validates
        # capacity >= sum(kv_lens) because it treats every row as an
        # independent arena span; that check is only satisfiable when each
        # row's KV length is <= the per-row arena span, which the widened
        # MTP stride guarantees.
        if self.caches is None:
            raise ValueError("MTP verify requires retained target caches from the previous cycle")
        model = self.model
        # Per-request causal KV and slots. The cursor at this point already
        # includes this cycle's pending acceptance (the previous retire
        # advanced it), so the committed history before this verify step is
        # cursor - pending. Row 0 (the proposed target token) writes at
        # arena_base + initial_context + committed_before; row 1 (the draft
        # proposal) writes the next slot. A rejected or padded row 1 is
        # computed at its own slot and then discarded, so committed history
        # and the prefilled prefix (slots 0..initial_context-1) are never
        # overwritten; the rollback removes only the uncommitted write.
        # Each request owns a distinct arena span inside its rank's arena,
        # so unrelated requests can never collide. Each row attends
        # everything up to and including itself: kv_len = slot_position + 1.
        rebind = []
        for rank in range(self.gpu_count):
            lane_q = verify_phys[rank * rows:(rank + 1) * rows]
            lane_pending = verify_q[rank * rows:(rank + 1) * rows]
            lane_phys = sum(lane_q)
            lane_kv = []
            lane_slots = []
            for local_row, q in enumerate(lane_q):
                global_row = rank * rows + local_row
                pending = lane_pending[local_row]
                committed_before = self.mtp_request_cursors[global_row] - pending
                if committed_before < 0:
                    raise ValueError("MTP verify cursor underflows the committed history")
                arena_base = local_row * self._request_arena_span
                row0_slot = arena_base + self.initial_context + committed_before
                row0_kv = self.initial_context + committed_before + 1
                lane_slots.append(row0_slot)
                lane_kv.append(row0_kv)
                for row_pos in range(1, q):
                    lane_slots.append(row0_slot + row_pos)
                    lane_kv.append(row0_kv + row_pos)
            # Arena capacity stays at the cycle0 declared value: verify
            # cycles reuse the same persistent tensors, so their declared
            # arena shape must match the cycle0 arena exactly. Only the
            # active row count and per-request KV lengths advance. The V4
            # owner validates capacity >= sum(kv_lens) and distinct slots;
            # with per-request accepted-length KV the rows of one request
            # share the same KV length and the padded rows reuse its slot,
            # so the slot count is the physical row count and the capacity
            # check uses the arena span, not a sum over rows.
            capacity = self.stride * rows
            if capacity < sum(lane_kv):
                raise ValueError(
                    "MTP verify working set exceeds the reused cycle0 cache arenas; "
                    "the scenario must declare larger per-row arenas")
            if len(set(lane_slots)) != len(lane_slots):
                raise ValueError(
                    "MTP verify slots must stay distinct per physical row")
            layer_cache = self.caches[rank]
            rebound = []
            for layer in range(self.layer_count):
                trace = self.traces[rank]
                layer_topk = self.topks[rank] if lane_phys <= self.topks[rank].shape[0] else trace.tensor(
                    f"step-{self.step_index}:layer-{layer}:topk-verify-pad", (lane_phys, model.index_topk), "int32", persistent=True)
                rebound.append(DeepseekV4DecoderLayer(trace, model, self.pool.name, f"step-{self.step_index}:layer-{layer}",
                    ForwardLocalGroup(trace), None, self.ropes[rank]["swa" if model.compress_ratios[layer] <= 1 else "compressed"],
                    layer_topk, layer_index=layer, q_lens=(1,) * lane_phys, kv_lens=tuple(lane_kv),
                    request_phases=("decode",) * lane_phys, slot_mapping=tuple(lane_slots),
                    cache_capacity_tokens=capacity, source_max_model_len=max(self.stride, max(lane_kv)),
                    linear_source_profile="vllm_0_30_logical_group128_fp32", source_use_deep_gemm=None,
                    hardware=None, resolution=None, invocation_id=None, indexer_selection_source="declared_causal_topk",
                    source_max_batched_tokens=lane_phys, ffn=_requires_ep_coordinator, mhc_workspace_scope="logical_math_only",
                    cache_tensors=layer_cache[layer]))
            rebind.append(tuple(rebound))
        self._verify_cache_override = tuple(rebind)
        # The verify step's second physical row carries the draft proposal
        # produced by the previous cycle's draft forward (or the cycle0
        # target token at cycle1), never a copy of the current target input.
        # Capture the tensors BEFORE the draft chain below overwrites
        # self.mtp_draft_ids with this cycle's new proposals.
        verify_draft_ids = self.mtp_draft_ids
        if verify_draft_ids is None:
            raise ValueError("MTP verify requires retained draft token lanes")
        try:
            graph, state = self._target_decode_step(target_ids, q_lens=verify_phys, draft_token_tensors=verify_draft_ids)
        finally:
            self._verify_cache_override = None
        graph = StepOperatorGraph(tuple(replace(n, attributes={**n.attributes,
            "source_component": MTP_VERIFY_COMPONENT}) for n in graph.nodes), graph.edges)
        verify_rows = state["mtp_verify_rows"]
        total_rows = sum(verify_phys)
        hidden = self.model.hidden_size
        # Draft consumption: the single NextN draft layer autoregressively
        # iterates k times per cycle to propose the next k tokens, each
        # iteration consuming the previous iteration's sampled output. The
        # first iteration embeds this cycle's post-verify target tokens (the
        # bonus/corrected token sampled by the verify step itself); later
        # iterations read the previous draft forward's own sampled tokens.
        # Hidden rows still come from this cycle's verify pass: the draft
        # layer conditions on the target hidden state at the verified
        # position, not on a fresh target forward.
        draft_states = []
        chain_tokens = self.mtp_draft_ids
        if chain_tokens is None:
            raise ValueError("MTP cycle requires retained draft token lanes")
        draft_inputs = []
        lane_phys = per_rank_q[0]
        verify_hidden = state["mtp_verify_hidden"]
        for rank, trace in enumerate(self.traces[:self.gpu_count]):
            prefix = f"step-{self.step_index - 1}:mtp-fuse"
            fused = trace.call(_node(trace, prefix + f"-r{rank}", OperatorType.GATHER,
                {"elements": lane_phys * hidden, "rows": lane_phys, "hidden": hidden},
                "bf16", "gather", {"gather_factor": 1, "index_count": lane_phys, "index_bytes": 4,
                    "scattered": True, "materialized_output": True}),
                (verify_hidden[rank],), shape=(lane_phys, hidden), dtype="bf16",
                controls=(target_ids[rank], chain_tokens[rank]))
            draft_inputs.append(fused)
        prev_draft_tokens = self.tokens
        for proposal in range(1, k + 1):
            # Every draft iteration embeds flat per-request sampled tokens:
            # iteration 1 embeds this cycle's post-verify target tokens (the
            # bonus/corrected token), iteration j>1 embeds iteration j-1's
            # sampled proposal. The retained (k, rows) chain from the
            # previous step feeds only this cycle's verify rows.
            draft_graph, draft_state = self._mtp_draft_forward(
                draft_inputs, cycle, proposal, prev_draft_tokens)
            draft_states.append((draft_graph, draft_state))
            if proposal < k:
                # Later chain iterations read this iteration's sampled
                # tokens (flat per-request) and its raw hidden rows.
                prev_draft_tokens = draft_state["draft_tokens"]
                draft_inputs = draft_state["verify_inputs"]
        draft_output_rows = sum(s["mtp_draft_output_rows"] for _, s in draft_states)
        # Retain the k-chain sampled proposals stacked per proposal so the
        # next verify maps accepted row j to actually produced proposal j.
        # Every chain iteration (cycle0 and verify cycles alike) collapses to
        # flat per-request sampled tokens, so the retained stack is always
        # (k, rows) and verify reads chain[j, r] for request r's row j.
        if k > 1:
            self.mtp_draft_ids = tuple(
                draft_states[0][1]["draft_tokens"][rank].trace.call(_node(
                    draft_states[0][1]["draft_tokens"][rank].trace,
                    f"step-{self.step_index - 1}:mtp:layer-61:draft-chain-retain",
                    OperatorType.GATHER,
                    {"elements": k * rows, "rows": k, "lane_rows": rows, "hidden": 1},
                    "int32", "gather",
                    {"gather_factor": 1, "index_count": k * rows, "index_bytes": 4,
                        "scattered": True, "materialized_output": True}),
                    tuple(s[1]["draft_tokens"][rank] for s in draft_states),
                    shape=(k, rows), dtype="int32")
                for rank in range(self.gpu_count))
        # Chain the k serial draft subgraphs into the step graph.
        for draft_graph, draft_state in draft_states:
            draft_graph = StepOperatorGraph(tuple(replace(n, attributes={**n.attributes,
                "source_component": MTP_SOURCE_COMPONENT}) for n in draft_graph.nodes), draft_graph.edges)
            existing = {n.node_id for n in graph.nodes}
            draft_nodes = tuple(n for n in draft_graph.nodes if n.node_id not in existing)
            final_ids = existing | {n.node_id for n in draft_nodes}
            draft_edges = tuple(e for e in draft_graph.edges
                if e.source in final_ids and e.destination in final_ids)
            graph = StepOperatorGraph(graph.nodes + draft_nodes, graph.edges + draft_edges)
        graph = StepOperatorGraph(tuple(replace(n, attributes={**n.attributes, "source_component": COMPONENT,
            "scenario_scheme": self.scheme, "scenario_gpu_count": self.gpu_count, "scenario_gpu_hardware_id": self.hardware_id,
            "scenario_gpu_compute_format": self.gpu_compute_format,
            "scenario_gpu_direct_link": self.gpu_direct_link,
            "microbatch_index": self.microbatch_index, "decode_step_index": self.step_index}) for n in graph.nodes), graph.edges)
        # Accepted drafts and real delivered tokens are per-request facts;
        # the padded physical rows of a rejected request are not. Only
        # active requests (q > 0) contribute accepted drafts; finished
        # requests (q == 0) contribute nothing.
        accepted_rows = sum(q - 1 for q in verify_q if q > 0)
        padded_rows = total_rows - sum(verify_q)
        delivered_this = max((q for q in verify_q), default=1) if any(q > 1 for q in verify_q) else 1
        state = {**state, "q_len": delivered_this, "mtp_cycle_index": cycle, "mtp_draft": True, "mtp_verification": True,
            "mtp_accepted_draft_rows": accepted_rows, "mtp_padded_draft_rows": padded_rows,
            "mtp_dual_query_rows": accepted_rows,
            "mtp_request_q": verify_q,
            "mtp_delivered_this_step": delivered_this,
            "mtp_delivered_tokens": self.mtp_delivered,
            "mtp_draft_output_rows": draft_output_rows}
        return graph, state

    def _mtp_draft_forward(self, verify_inputs, cycle, proposal, draft_token_tensors):
        # One source NextN draft layer (the model's single MTP layer),
        # autoregressively iterated `proposal` times this cycle: iteration 1
        # consumes the target verify hidden rows and this cycle's target
        # sampled tokens (the bonus/corrected token), iteration j>1 consumes
        # iteration j-1's own hidden rows and sampled tokens. Fused
        # [embedding(drafted token) | verify hidden] rows, the SWA-only
        # kernel ratio-1 slot, the shared router/routes and the existing
        # FPGA EP64 placement. Draft weights/KV residency stay in the
        # capacity owner; nothing here asserts a measured layout. All token
        # inputs are flat per-request (rows,) sampled-token lanes.
        model = self.model
        hidden = model.hidden_size
        request_ids = self.local_request_ids
        draft_ids = draft_token_tensors
        if draft_ids is None:
            raise ValueError("MTP draft requires retained drafted tokens")
        kv = self.initial_context + self.step_index + proposal
        n_requests = self.local_rows
        contexts = []
        for rank, trace in enumerate(self.traces[:self.gpu_count]):
            prefix = f"step-{self.step_index - 1}:mtp-draft-p{proposal}"
            x = verify_inputs[rank]
            total_rows = x.shape[0]
            ids = draft_ids[rank].view_as_shape(n_requests)
            embedded = SymbolicEmbedding(trace, prefix + f"-r{rank}:draft-embedding", self.pool.name, model.hidden_size,
                "bf16", vocab_size=model.vocab_size)(ids)
            ids_expanded = trace.call(_node(trace, prefix + f"-r{rank}:draft-expand", OperatorType.GATHER,
                {"elements": total_rows * hidden, "rows": total_rows, "hidden": hidden}, "bf16", "gather",
                {"gather_factor": 1, "index_count": total_rows, "index_bytes": 4, "scattered": True,
                    "materialized_output": True}),
                (embedded,), shape=(total_rows, hidden), dtype="bf16", controls=(x,))
            if x.dtype == "bf16":
                hidden_state = x
            else:
                # Verify lanes carried token ids shaped (rows, hidden) as a
                # broadcast of the per-request id; select row0 per request
                # and embed to hidden width.
                lane_ids = trace.call(_node(trace, prefix + f"-r{rank}:verify-id-select", OperatorType.GATHER,
                    {"elements": total_rows, "rows": total_rows, "hidden": 1}, x.dtype, "gather",
                    {"gather_factor": 1, "index_count": total_rows, "index_bytes": 4, "scattered": True,
                        "materialized_output": True}),
                    (x,), shape=(total_rows,), dtype=x.dtype, controls=(x,))
                hidden_state = SymbolicEmbedding(trace, prefix + f"-r{rank}:verify-embedding", self.pool.name, model.hidden_size,
                    "bf16", vocab_size=model.vocab_size)(lane_ids)
            merged = SymbolicConcat(trace, prefix + f"-r{rank}:eh-merge", self.pool.name)(hidden_state, ids_expanded)
            eh = _matrix(trace, prefix + f"-r{rank}:eh-proj", merged, hidden, (total_rows,))
            eh = SymbolicAdd(trace, prefix + f"-r{rank}:eh-add", self.pool.name)(eh, hidden_state)
            positions = trace.tensor(prefix + f"-r{rank}:positions", (total_rows,), "int64")
            layer = DeepseekV4DecoderLayer(trace, model, self.pool.name, prefix + f"-r{rank}:layer-61",
                ForwardLocalGroup(trace), None, self.ropes[rank]["swa"],
                self.topks[rank] if total_rows <= self.topks[rank].shape[0] else trace.tensor(
                    prefix + f"-r{rank}:layer-61:topk-pad", (total_rows, model.index_topk), "int32", persistent=True),
                layer_index=0, q_lens=(1,) * total_rows, kv_lens=(kv,) * total_rows,
                request_phases=("decode",) * total_rows,
                slot_mapping=tuple(r * self.stride + kv - 1 for r in range(total_rows)),
                cache_capacity_tokens=self.stride * total_rows, source_max_model_len=self.stride,
                linear_source_profile="vllm_0_30_logical_group128_fp32", source_use_deep_gemm=None,
                hardware=None, resolution=None, invocation_id=None, indexer_selection_source="declared_causal_topk",
                source_max_batched_tokens=total_rows, ffn=_requires_ep_coordinator, mhc_workspace_scope="logical_math_only")
            x, residual, post_mix, res_mix = layer.prepare_ffn(eh, positions, None, None, None)
            contexts.append({"trace": trace, "x": x, "ids": ids, "residual": residual,
                "post_mix": post_mix, "res_mix": res_mix})
        routes = seeded_expert_routes(self.microbatch_size, model.num_experts, model.num_experts_per_tok,
            source_id="flash_fp4_decode_mtp_draft_routes", root_seed=self.root_seed,
            moe_invocation_id=f"mb-{self.microbatch_index}:step-{self.step_index - 1}:mtp:layer-61:p{proposal}")
        hist = Counter(e for row in routes for e in row)
        prefix = f"step-{self.step_index - 1}:mtp:layer-61:p{proposal}"
        inputs = []
        for rank, ctx in enumerate(contexts):
            trace = ctx["trace"]
            x = ctx["x"]
            local = request_ids[rank]
            rows_here = x.shape[0]
            # Draft expert inputs are per verify row; each request owns
            # rows_here // len(local) consecutive rows.
            group_rows = rows_here // len(local)
            logits, _ = SymbolicLinear(trace, prefix + f"-r{rank}:router", self.pool.name,
                hidden, model.num_experts, kind=OperatorType.ROUTER, output_dtype="fp32")(x)
            ids_here = ctx["ids"]
            if ids_here.shape[0] != rows_here:
                ids_lane = trace.call(_node(trace, prefix + f"-r{rank}:ids-expand", OperatorType.GATHER,
                    {"elements": rows_here, "rows": rows_here, "hidden": 1}, ids_here.dtype, "gather",
                    {"gather_factor": 1, "index_count": rows_here, "index_bytes": 4, "scattered": True,
                        "materialized_output": True}),
                    (ids_here,), shape=(rows_here,), dtype=ids_here.dtype, controls=(x,))
            else:
                ids_lane = ids_here
            weights, selected = SymbolicV4Routing(trace, prefix + f"-r{rank}:route", self.pool.name,
                model, layer_index=0)(x, logits, ids_lane)
            writer = trace._writers[selected.view.allocation_id]
            trace._nodes[writer] = trace._nodes[writer].with_attributes({**trace._nodes[writer].attributes,
                "assumed_topk_ids": tuple(routes[t] for t in local for _ in range(group_rows))})
            per_request = len(local)
            fragments = tuple(x.narrow(0, r * group_rows, 1) for r in range(per_request))
            lane = _gather(trace, prefix + f"-r{rank}:expert-lane", fragments, per_request, hidden, controls=(selected,))
            inputs.append((lane, local, weights))
        routed = self._experts(tuple(inputs), routes, prefix)
        if self.fpga_intra_card_tp2 and self.scheme == "dp8_fpga":
            routed, active_cards, tp2_combine_link = routed
        outputs = []
        hidden_outs = []
        for rank, ctx in enumerate(contexts):
            trace, x = ctx["trace"], ctx["x"]
            rows_here = x.shape[0]
            per_request = len(request_ids[rank])
            group_rows = rows_here // per_request
            hc_mult = model.hc_mult
            hidden_row = hidden // hc_mult
            lane = routed[rank]
            if lane.shape[0] != rows_here:
                lane_rows = lane.shape[0]
                fragments = tuple(lane.narrow(0, r * max(1, lane_rows // per_request), 1) for r in range(per_request) if r * max(1, lane_rows // per_request) < lane_rows)
                lane = trace.call(_node(trace, prefix + f"-r{rank}:combine-reduce", OperatorType.GATHER,
                    {"elements": per_request * hidden, "rows": per_request, "hidden": hidden}, "bf16", "gather",
                    {"gather_factor": 1, "index_count": per_request, "index_bytes": 4, "scattered": True,
                        "materialized_output": True}),
                    (lane,), shape=(per_request, hidden), dtype="bf16", controls=(x,))
                if x.dtype == "bf16":
                    res_flat = ctx["residual"].narrow(0, 0, 1).view_as_shape((1, hidden * hc_mult))
                    post_flat = ctx["post_mix"].narrow(0, 0, 1).view_as_shape((1, hc_mult))
                    resm_flat = ctx["res_mix"].narrow(0, 0, 1).view_as_shape((1, hc_mult * hc_mult))
                    x = trace.call(_node(trace, prefix + f"-r{rank}:verify-row-reduce", OperatorType.GATHER,
                        {"elements": per_request * hidden, "rows": per_request, "hidden": hidden}, "bf16", "gather",
                        {"gather_factor": 1, "index_count": per_request, "index_bytes": 4, "scattered": True,
                            "materialized_output": True}),
                        (x.narrow(0, 0, 1),), shape=(per_request, hidden), dtype="bf16", controls=(x,))
                    residual = trace.call(_node(trace, prefix + f"-r{rank}:residual-reduce", OperatorType.GATHER,
                        {"elements": per_request * hidden * hc_mult, "rows": per_request, "hidden": hidden * hc_mult}, "bf16", "gather",
                        {"gather_factor": 1, "index_count": per_request, "index_bytes": 4, "scattered": True,
                            "materialized_output": True}),
                        (res_flat,), shape=(per_request, hidden * hc_mult), dtype="bf16", controls=(x,))
                    post_mix = trace.call(_node(trace, prefix + f"-r{rank}:postmix-reduce", OperatorType.GATHER,
                        {"elements": per_request * hc_mult, "rows": per_request, "hidden": 1}, "fp32", "gather",
                        {"gather_factor": 1, "index_count": per_request, "index_bytes": 4, "scattered": True,
                            "materialized_output": True}),
                        (post_flat,), shape=(per_request, hc_mult), dtype="fp32", controls=(x,))
                    res_mix = trace.call(_node(trace, prefix + f"-r{rank}:resmix-reduce", OperatorType.GATHER,
                        {"elements": per_request * hc_mult * hc_mult, "rows": per_request, "hidden": hc_mult}, "fp32", "gather",
                        {"gather_factor": 1, "index_count": per_request, "index_bytes": 4, "scattered": True,
                            "materialized_output": True}),
                        (resm_flat,), shape=(per_request, hc_mult * hc_mult), dtype="fp32", controls=(x,))
                    residual = residual.view_as_shape((per_request, hc_mult, hidden))
                    post_mix = post_mix.view_as_shape((per_request, hc_mult, 1))
                    res_mix = res_mix.view_as_shape((per_request, hc_mult, hc_mult))
                else:
                    residual = ctx["residual"]
                    post_mix = ctx["post_mix"]
                    res_mix = ctx["res_mix"]
                total_rows = per_request
            else:
                residual = ctx["residual"]
                post_mix = ctx["post_mix"]
                res_mix = ctx["res_mix"]
                total_rows = x.shape[0]
            x = SymbolicAdd(trace, prefix + f"-r{rank}:shared-add", self.pool.name)(lane, x)
            hidden_out = SymbolicMHC(trace, prefix + f"-r{rank}:final-mhc-post", self.pool.name, model, None,
                variant="mhc_post", source_use_deep_gemm=None, workspace_scope="logical_math_only")(
                    x, residual, post_mix, res_mix)
            hidden_outs.append(hidden_out)
            hidden_out = SymbolicMHC(trace, prefix + f"-r{rank}:hc-head", self.pool.name, model, None,
                variant="hc_head", source_use_deep_gemm=None, workspace_scope="logical_math_only")(hidden_out)
            hidden_out = SymbolicRMSNorm(trace, prefix + f"-r{rank}:final-norm", self.pool.name, hidden,
                model.target_semantics.rms_norm_eps)(hidden_out)
            indices = trace.tensor(prefix + f"-r{rank}:logits-indices", (total_rows,), "int32")
            selected = SymbolicLogitsRowSelect(trace, prefix + f"-r{rank}:logits-select", self.pool.name)(
                hidden_out, indices, selected_indices=tuple(range(total_rows)))
            logits, _ = SymbolicLinear(trace, prefix + f"-r{rank}:lm-head", self.pool.name, hidden,
                model.vocab_size, kind=OperatorType.LM_HEAD)(selected)
            outputs.append(SymbolicGreedy(trace, prefix + f"-r{rank}:sampler", self.pool.name)(logits))
        self.mtp_draft_ids = tuple(outputs)
        # TP2 intra-card all-reduce edges for this draft chain must be
        # recorded before the draft graph closes: the combine node of the
        # last _experts call may live in this draft subgraph. Both the
        # all-reduce nodes (pair-leader qualified) and the combine node
        # (global leader qualified) live in the global leader's trace.
        # Idle cards contribute placeholder lanes directly and add no
        # ordering edge.
        if self.fpga_intra_card_tp2 and self.scheme == "dp8_fpga":
            leader = self.traces[0]
            combine_id = leader.qualify(prefix + ":expert-combine")
            for card in range(self.fpga_cards):
                if not active_cards[card]:
                    continue
                pair_leader = self.traces[self.gpu_count + 2 * card]
                ar_id = (f"flash-fp4:mb-{self.microbatch_index}:rank-{pair_leader.rank}:"
                    + prefix + f":expert-group-tp2-card{card}:down-all-reduce")
                edge = OperatorEdge(ar_id, combine_id)
                if edge not in leader._edges:
                    leader._edges.append(edge)
        # Raw post-MoE hidden rows feed the next serial draft iteration.
        next_inputs = []
        for rank, ctx in enumerate(contexts):
            trace = ctx["trace"]
            rows_here = ctx["x"].shape[0]
            fused = trace.call(_node(trace, prefix + f"-r{rank}:next-fuse", OperatorType.GATHER,
                {"elements": rows_here * hidden, "rows": rows_here, "hidden": hidden},
                "bf16", "gather", {"gather_factor": 1, "index_count": rows_here, "index_bytes": 4,
                    "scattered": True, "materialized_output": True}),
                (hidden_outs[rank],), shape=(rows_here, hidden), dtype="bf16",
                controls=(outputs[rank],))
            next_inputs.append(fused)
        graph = StepOperatorGraph(tuple(n for t in self.traces for n in t._nodes.values()),
            tuple(e for t in self.traces for e in t._capture_program_edges()))
        state = {"mtp_draft_output_rows": sum(o.shape[0] for o in outputs),
            "draft_tokens": tuple(outputs), "verify_inputs": tuple(next_inputs),
            "global_histograms": (tuple(hist[e] for e in range(model.num_experts)),)}
        return graph, state

    def retire(self):
        """Whole-step barrier; MTP cycles finalize delivery and feedback."""
        super().retire()
        if not self.mtp_enabled:
            return
        self.mtp_cycle_index += 1
        rows = self.local_rows
        request_ids = self.local_request_ids
        cycle = self.mtp_cycle_index
        draft = self.mtp_draft_ids
        target = self.mtp_target_ids
        # Per-request acceptance and output cursors for the cycle that is
        # about to run: the seeded chained-acceptance draw and the per-request
        # tail bound are independent; one request's delivery never advances
        # another request's cursor. A finished request proposes no draft.
        # mtp_acceptance entries are 1..1+k: 1 + accepted drafts this cycle.
        acceptance = []
        cursors = []
        k = self.mtp_spec_tokens
        for r in range(self.gpu_count):
            for row in range(rows):
                cursor = self.mtp_request_cursors[r * rows + row]
                accepted = mtp_accepted_drafts(self.root_seed, self.microbatch_index,
                    request_ids[r][row], cycle, k, self.mtp_accept_prob)
                # Tail: the last cycle delivers only the remaining tokens
                # (the bonus token first, then accepted drafts); a finished
                # request proposes and delivers nothing.
                delivered = min(1 + accepted, self.max_steps - cursor)
                acceptance.append(delivered)
                cursors.append(cursor + delivered)
        self.mtp_delivered = min(self.mtp_request_cursors)
        self.mtp_acceptance = tuple(acceptance)
        # Cursors advance only after this cycle's verify rows are charged,
        # so the pending acceptance for the next cycle never leaks into the
        # current cycle's KV/slot computation.
        self.mtp_request_cursors = tuple(cursors)
        # Token lanes for the next cycle were produced by this cycle's
        # steps: self.tokens holds the target model's post-verify tokens
        # (the next target input for every request, accepted or rejected),
        # and self.mtp_draft_ids holds the draft head's proposals. Cycle0
        # already ran the first real draft forward, so the cycle0 retire
        # keeps that draft output instead of substituting the target token.
        if draft is None:
            raise ValueError("MTP retirement requires a retained draft forward output")
        self.mtp_target_ids = self.tokens
        self.mtp_draft_ids = draft

    def _target_decode_step(self, token_tensors, q_lens=None, draft_token_tensors=None):
        model, index = self.model, self.step_index
        v41 = model.model_type == "deepseek_v41"
        cycle = self.mtp_cycle_index
        k = self.mtp_spec_tokens
        kv, tp = self.initial_context + index + 1, self.scheme == "tp8_ep8"
        rows = self.microbatch_size if tp else self.local_rows
        n_verify = rows
        n_phys = rows
        n_cap = self.stride * rows
        n_batched = rows
        if q_lens is not None:
            if tp or len(q_lens) != self.gpu_count * rows or min(q_lens) < 1:
                raise ValueError("verification q rows disagree with the DP decode geometry")
            if min(q_lens) < 1 or max(q_lens) > 1 + self.mtp_spec_tokens:
                raise ValueError("MTP verification rows must be 1..1+spec_tokens per request")
            n_verify = max(q_lens)
            n_phys = sum(q_lens) // self.gpu_count
            n_cap = self.stride * n_phys
            n_batched = n_phys
        if self.mtp_enabled and index > 0 and q_lens is None:
            raise ValueError("MTP target steps after cycle0 must declare verification rows")
        if (not self.mtp_enabled or q_lens is None) and any(t.shape[0] != rows or t.trace is not self.traces[r] for r, t in enumerate(token_tensors)):
            raise ValueError("decode step token tensors disagree with the per-rank lanes")
        if self.mtp_enabled and q_lens is not None:
            expected_phys = tuple(1 + (self.mtp_spec_tokens if any(q > 1 for q in self.mtp_acceptance) else 0)
                for _ in range(self.gpu_count * rows))
            if tuple(q_lens) != expected_phys:
                raise ValueError("MTP physical verify rows disagree with the declared acceptance stream")
        group = (ForwardCollectiveGroup(self.traces[:self.gpu_count], namespace=f"mb-{self.microbatch_index}:step-{index}",
            participant_nic_ids=() if self.gpu_direct_link == "hsl" else
                tuple("gpu-nic:" + str(r // 2) for r in range(self.gpu_count))) if tp else None)
        config = self.pool.collective_for("all_reduce") if tp else None
        contexts = []
        n_phys = rows if q_lens is None else max(q_lens) * rows
        for rank, trace in enumerate(self.traces[:self.gpu_count]):
            prefix = f"step-{index}"
            ids = token_tensors[rank].view_as_shape(rows)
            if q_lens is not None:
                # Every physical verify row carries its own input id: row 0
                # is the proposed target token; the j-th extra row of an
                # accepting request is the retained proposal produced by the
                # previous cycle's draft-chain iteration j. Padded rows reuse
                # the target token (computed and discarded). The verify step
                # consumes both the target lanes and the per-iteration draft
                # lanes produced by the previous cycle's steps.
                if draft_token_tensors is None:
                    raise ValueError("MTP verify requires retained draft token lanes")
                if q_lens is not None and k > 1:
                    # Verify cycles on grouped rows: each rank's retained
                    # chain covers its own lane_phys rows, so the verify
                    # row for request r, slot j reads chain[j, r].
                    draft_lane = draft_token_tensors[rank].view_as_shape((k, rows))
                else:
                    # Cycle0 retained chain is flat per-request (k, rows).
                    draft_lane = draft_token_tensors[rank].view_as_shape((k, rows))
                lane_q = q_lens[rank * rows:(rank + 1) * rows]
                fragments = []
                for row, q in enumerate(lane_q):
                    base = ids.narrow(0, row, 1)
                    fragments.append(base)
                    for extra in range(1, q):
                        fragments.append(draft_lane.narrow(0, extra - 1, 1).narrow(1, row, 1).view_as_shape((1,)))
                ids = trace.call(_node(trace, f"step-{index}:ids-expand",
                    OperatorType.GATHER, {"elements": n_phys, "rows": n_phys, "hidden": 1},
                    "int32", "gather", {"gather_factor": 1, "index_count": n_phys, "index_bytes": 4,
                        "scattered": True, "materialized_output": True}),
                    (ids,), shape=(n_phys,), dtype="int32", controls=())
                ids = trace.call(_node(trace, f"step-{index}:ids-verify-rows",
                    OperatorType.GATHER, {"elements": n_phys, "rows": n_phys, "hidden": 1},
                    "int32", "gather", {"gather_factor": 1, "index_count": n_phys, "index_bytes": 4,
                        "scattered": True, "materialized_output": True}),
                    (ids, *fragments[1:]), shape=(n_phys,), dtype="int32", controls=())
            positions = trace.tensor(prefix + ":positions", (n_phys,), "int64")
            hidden = SymbolicEmbedding(trace, prefix + ":embedding", self.pool.name, model.hidden_size,
                "bf16", vocab_size=model.vocab_size)(ids)
            positions_use = positions
            hidden_use = hidden
            if tp:
                writer = trace._writers[hidden.view.allocation_id]
                trace._nodes[writer] = trace._nodes[writer].with_attributes({**trace._nodes[writer].attributes,
                    "sampled_token_values": "unknown",
                    "embedding_payload_scope": "all_row_upper_bound_per_tp_vocabulary_shard"})
                hidden = group.call(prefix + ":embedding-all-reduce", hidden,
                    pool_name=self.pool.name, config=config, inplace=False)
            if q_lens is None:
                n_verify = rows
                n_phys = rows
                n_batched = rows
                n_cap = self.stride * rows
                layer_cache = None if self.caches is None else self.caches[rank]
            else:
                layer_cache = None if self._verify_cache_override is None else self._verify_cache_override[rank]
                if layer_cache is not None:
                    # Verify cycles replay the layer objects constructed once
                    # by _mtp_step against the cycle0 arenas; this branch is
                    # only the non-MTP fallback, which never sets the
                    # override.
                    contexts.append({"trace": trace, "ids": ids, "positions": positions_use, "hidden": hidden_use,
                        "layers": tuple(layer_cache), "residual": None, "post_mix": None, "res_mix": None})
                    continue
            layer_objs = []
            if v41:
                shared_compressed, shared_index = {}, {}
            for layer in range(self.layer_count):
                slots = tuple(row * self.stride + kv - 1 for row in range(rows))
                v41_layer = ({
                    "shared_compressed_caches": shared_compressed, "shared_index_caches": shared_index,
                    "candidate_block_buffer": self.candidates[rank],
                    "gather_config": self.pool.collective_for("all_gather") if tp else None,
                    "engram_buffers": self.engram_buffers[rank][layer]
                        if layer in self.engram_buffers[rank] else None,
                    "external_engram_lookup": self.scheme == "dp8_fpga",
                } if v41 else {})
                layer_objs.append(DeepseekV4DecoderLayer(trace, model, self.pool.name, prefix + f":layer-{layer}",
                    group if tp else ForwardLocalGroup(trace), config,
                    self.ropes[rank]["swa" if model.compress_ratios[layer] <= 1 else "compressed"],
                    self.topks[rank], layer_index=layer,
                    q_lens=(1,) * rows,
                    kv_lens=(kv,) * rows,
                    request_phases=("decode",) * rows,
                    slot_mapping=slots,
                    cache_capacity_tokens=self.stride * rows,
                    source_max_model_len=self.stride,
                    linear_source_profile="vllm_0_30_logical_group128_fp32",
                    source_use_deep_gemm=None,
                    hardware=None,
                    resolution=None,
                    invocation_id=None,
                    indexer_selection_source="declared_causal_topk",
                    source_max_batched_tokens=rows,
                    ffn=_requires_ep_coordinator,
                    mhc_workspace_scope="logical_math_only",
                    cache_tensors=None if layer_cache is None else layer_cache[layer], **v41_layer))
            if v41:
                layer_objs[0].pre.broadcast_weight = self.broadcast_weights[rank]
                history = trace.tensor(prefix + ":declared-decode-lookback", (rows, 3), "int32")
                hashes, keep = SymbolicV41NgramHash(trace, prefix + ":engram-hash", self.pool.name)(
                    ids, positions, history, query_lens=(1,) * rows,
                    context_lens=(kv - 1,) * rows, vocab_size=model.vocab_size)
                for layer in layer_objs:
                    if layer.engram is not None:
                        eng = layer.engram
                        if self.scheme != "dp8_fpga":
                            eng.prepare(hashes.narrow(1, eng.table_index, 1).view_as_shape(rows, 24), keep)
            contexts.append({"trace": trace, "ids": ids, "positions": positions_use, "hidden": hidden_use,
                "layers": tuple(layer_objs), "residual": None, "post_mix": None, "res_mix": None, "pre_mix": None})
            if v41 and self.scheme == "dp8_fpga":
                contexts[-1].update(engram_hashes=hashes, engram_keep=keep)
        if v41 and self.scheme == "dp8_fpga":
            for layer in model.v41_semantics.engram_layer_ids:
                if layer < self.layer_count:
                    self._prepare_fpga_engram(contexts, layer, index)
        if q_lens is not None:
            for rank, ctx in enumerate(contexts):
                trace = ctx["trace"]
                lane_phys_here = sum(q_lens[rank * rows:(rank + 1) * rows])
                _ = lane_phys_here
        histograms = []
        for layer in range(self.layer_count):
            routes = seeded_expert_routes(self.microbatch_size, model.num_experts, model.num_experts_per_tok, source_id="flash_fp4_decode_common_routes",
                root_seed=self.root_seed, moe_invocation_id=f"mb-{self.microbatch_index}:step-{index}:layer-{layer}")
            hist = Counter(e for row in routes for e in row)
            histograms.append(tuple(hist[e] for e in range(model.num_experts)))
            inputs, shared = [], []
            prefix = f"step-{index}:layer-{layer}"
            for rank, ctx in enumerate(contexts):
                trace = ctx["trace"]
                if v41:
                    x, ctx["residual"], ctx["post_mix"], ctx["res_mix"], ctx["pre_mix"] = ctx["layers"][layer].prepare_ffn(
                        ctx["hidden"], ctx["positions"], ctx["post_mix"], ctx["res_mix"], ctx["residual"], ctx["pre_mix"])
                else:
                    layer_state = (ctx["post_mix"], ctx["res_mix"], ctx["residual"]) if layer == 0 else (None, None, None)
                    x, ctx["residual"], ctx["post_mix"], ctx["res_mix"] = ctx["layers"][layer].prepare_ffn(
                        ctx["hidden"], ctx["positions"], *layer_state)
                x_rows = x.shape[0]
                if q_lens is not None:
                    # Every physical verify row keeps its own router input and
                    # expert routes; nothing is collapsed to one row per
                    # request before routing.
                    ids_now = ctx["ids"]
                    logits, _ = SymbolicLinear(trace, prefix + ":router", self.pool.name,
                        model.hidden_size, model.num_experts, kind=OperatorType.ROUTER, output_dtype="fp32")(x)
                    weights, selected = SymbolicV4Routing(trace, prefix + ":route", self.pool.name,
                        model, layer_index=layer)(x, logits, ids_now)
                    writer = trace._writers[selected.view.allocation_id]
                    verify_routes = {}
                    lane_q = q_lens[rank * rows:(rank + 1) * rows]
                    cursor = 0
                    for row, q in enumerate(lane_q):
                        global_request = self.local_request_ids[rank][row]
                        for i in range(q):
                            verify_routes[cursor + i] = global_request
                        cursor += q
                    trace._nodes[writer] = trace._nodes[writer].with_attributes(
                        {**trace._nodes[writer].attributes,
                            "assumed_topk_ids": tuple(routes[verify_routes[i]] for i in range(x.shape[0]))})
                    source_rows = tuple(range(x.shape[0]))
                    lane = _gather(trace, prefix + ":expert-lane",
                        tuple(x.narrow(0, row, 1) for row in source_rows), x.shape[0], model.hidden_size,
                        controls=(selected,))
                    lane_weights = weights
                    inputs.append((lane, tuple(verify_routes[i] for i in range(x.shape[0])), lane_weights))
                    output = _mlp(trace, prefix + ":shared", x,
                        model.moe_intermediate_size // (self.gpu_count if tp else 1),
                        (x.shape[0],), model.swiglu_limit)
                    if tp:
                        output = group.call(prefix + ":shared-all-reduce", output, pool_name=self.pool.name,
                            config=config, inplace=False)
                    shared.append(output)
                    continue
                logits, _ = SymbolicLinear(trace, prefix + ":router", self.pool.name,
                    model.hidden_size, model.num_experts, kind=OperatorType.ROUTER, output_dtype="fp32")(x)
                weights, selected = SymbolicV4Routing(trace, prefix + ":route", self.pool.name,
                    model, layer_index=layer)(x, logits, ctx["ids"])
                writer = trace._writers[selected.view.allocation_id]
                trace._nodes[writer] = trace._nodes[writer].with_attributes({**trace._nodes[writer].attributes,
                    "assumed_topk_ids": routes if tp else tuple(routes[t] for t in self.local_request_ids[rank])})
                local = tuple(range(rank, self.microbatch_size, self.gpu_count))
                source_rows = local if tp else tuple(range(self.local_rows))
                fragments = tuple(x.narrow(0, row, 1) for row in source_rows)
                lane = _gather(trace, prefix + ":expert-lane", fragments, self.local_rows, model.hidden_size,
                    controls=(selected,))
                lane_weights = (_gather(trace, prefix + ":expert-lane-weights",
                    tuple(weights.narrow(0, row, 1) for row in source_rows), self.local_rows, 6) if tp else weights)
                inputs.append((lane, local, lane_weights))
                output = _mlp(trace, prefix + ":shared", x, model.moe_intermediate_size // (self.gpu_count if tp else 1),
                    (rows,), model.swiglu_limit)
                if tp:
                    output = group.call(prefix + ":shared-all-reduce", output, pool_name=self.pool.name,
                        config=config, inplace=False)
                shared.append(output)
            routed = self._experts(tuple(inputs), routes, prefix)
            if self.fpga_intra_card_tp2 and self.scheme == "dp8_fpga":
                routed, _active, _tp2_link = routed
            if tp:
                # Each GPU owns its original16 requests after expert combine.
                # All-gather restores the replicated TP attention row order.
                traffic = tuple(tuple(0 if i == j else self.local_rows * model.hidden_size * 2 for j in range(self.gpu_count))
                    for i in range(self.gpu_count))
                routed, _, _ = _exchange(self.traces[:self.gpu_count], routed, (self.microbatch_size,) * self.gpu_count, traffic,
                    name=prefix + ":restore-tp-rows", operation="all_gather", link=self.gpu_direct_link)
                routed = tuple(_gather(trace, prefix + ":restore-natural-request-order",
                    tuple(output.narrow(0, request % self.gpu_count * self.local_rows + request // self.gpu_count, 1) for request in range(self.microbatch_size)),
                    self.microbatch_size, model.hidden_size) for trace, output in zip(self.traces[:self.gpu_count], routed, strict=True))
            for rank, ctx in enumerate(contexts):
                trace = ctx["trace"]
                lane = routed[rank]
                shared_lane = shared[rank]
                if q_lens is not None:
                    pad_to_here = max(q_lens) * rows
                    if True:
                        reps = pad_to_here // rows if pad_to_here % rows == 0 else 1
                        lane = trace.call(_node(trace, prefix + ":routed-expand",
                            OperatorType.GATHER, {"elements": pad_to_here * model.hidden_size,
                                "rows": pad_to_here, "hidden": model.hidden_size},
                            "bf16", "gather", {"gather_factor": 1, "index_count": pad_to_here, "index_bytes": 4,
                                "scattered": True, "materialized_output": True}),
                            (lane,), shape=(pad_to_here, model.hidden_size), dtype="bf16", controls=())
                        shared_lane = trace.call(_node(trace, prefix + ":shared-expand",
                            OperatorType.GATHER, {"elements": pad_to_here * model.hidden_size,
                                "rows": pad_to_here, "hidden": model.hidden_size},
                            "bf16", "gather", {"gather_factor": 1, "index_count": pad_to_here, "index_bytes": 4,
                                "scattered": True, "materialized_output": True}),
                            (shared_lane,), shape=(pad_to_here, model.hidden_size), dtype="bf16", controls=())
                ctx["hidden"] = SymbolicAdd(ctx["trace"], prefix + ":shared-add", self.pool.name)(
                    lane, shared_lane)
                if q_lens is not None:
                    pad_to_here = max(q_lens) * rows
                    hc_mult = model.hc_mult
                    for key, shape_tail in (("residual", (hc_mult, model.hidden_size)), ("post_mix", (hc_mult, 1)), ("res_mix", (hc_mult, hc_mult))):
                        value = ctx[key]
                        if value.shape[0] != pad_to_here:
                            flat = value.narrow(0, 0, 1).view_as_shape((1, prod(value.shape[1:])))
                            expanded = trace.call(_node(trace, prefix + f":{key}-final-expand",
                                OperatorType.GATHER, {"elements": pad_to_here * prod(value.shape[1:]),
                                    "rows": pad_to_here, "hidden": prod(value.shape[1:])},
                                value.dtype, "gather", {"gather_factor": 1, "index_count": pad_to_here,
                                    "index_bytes": 4, "scattered": True, "materialized_output": True}),
                                (flat,), shape=(pad_to_here, prod(value.shape[1:])), dtype=value.dtype, controls=())
                            ctx[key] = expanded.view_as_shape((pad_to_here, *shape_tail))
        outputs = []
        for rank, ctx in enumerate(contexts):
            trace, hidden, prefix = ctx["trace"], ctx["hidden"], f"step-{index}"
            hidden = SymbolicMHC(trace, prefix + ":final-mhc-post", self.pool.name, model, None,
                variant="mhc_post", source_use_deep_gemm=None, workspace_scope="logical_math_only")(
                    hidden, ctx["residual"], ctx["post_mix"], ctx["res_mix"])
            if v41:
                hidden = SymbolicV41HCCollapse(trace, prefix + ":hc-collapse", self.pool.name)(hidden, ctx["pre_mix"])
            else:
                hidden = SymbolicMHC(trace, prefix + ":hc-head", self.pool.name, model, None,
                    variant="hc_head", source_use_deep_gemm=None, workspace_scope="logical_math_only")(hidden)
            hidden = SymbolicRMSNorm(trace, prefix + ":final-norm", self.pool.name, model.hidden_size,
                model.target_semantics.rms_norm_eps)(hidden)
            indices = trace.tensor(prefix + ":logits-indices", (rows,), "int32")
            selected = SymbolicLogitsRowSelect(trace, prefix + ":logits-select", self.pool.name)(
                hidden, indices, selected_indices=tuple(range(rows)))
            if tp:
                logits = SymbolicTPLogitsProcessor(trace, prefix + ":lm-head", self.pool.name,
                    hidden_size=model.hidden_size, vocab_size=model.vocab_size, group=group,
                    config=self.pool.collective_for("all_gather"))(selected)
            else:
                logits, _ = SymbolicLinear(trace, prefix + ":lm-head", self.pool.name, model.hidden_size,
                    model.vocab_size, kind=OperatorType.LM_HEAD)(selected)
            outputs.append(SymbolicGreedy(trace, prefix + ":sampler", self.pool.name)(logits))
        self.layers = tuple(ctx["layers"] for ctx in contexts)
        if q_lens is None:
            # Only the plain target step creates new arenas; verify cycles
            # reuse the cycle0 arenas via _verify_cache_override and must
            # not overwrite the retained cache tensors.
            self.caches = tuple(tuple(d.attn.cache_tensors for d in layers) for layers in self.layers)
            if v41:
                self.engram_buffers = tuple({i: (layer.engram.table, layer.engram.staging)
                    for i, layer in enumerate(layers) if layer.engram is not None} for layers in self.layers)
        self.tokens = tuple(outputs)
        if tp:
            graph = group.graph
        else:
            graph = StepOperatorGraph(tuple(n for t in self.traces for n in t._nodes.values()),
                tuple(e for t in self.traces for e in t._capture_program_edges()))
        state = {"step_index": index, "kv_length": kv, "position": kv - 1,
            "microbatch_index": self.microbatch_index, "global_histograms": tuple(histograms),
            "initial_context_tokens": self.initial_context, "requests": self.microbatch_size,
            "sampler_node_ids": tuple(t._writers[o.view.allocation_id] for t, o in zip(self.traces[:self.gpu_count], outputs)),
            "input_token_source": "declared_first_token" if index == 0 else "retained_previous_sampler",
            "cache_input_source": "declared_prefilled_KV" if index == 0 else "retained_previous_KV"}
        # q_len is per-request delivered tokens this step. The MTP owner
        # sets it from the per-request acceptance stream after the shared
        # target step returns; physical padded rows never count here.
        if not self.mtp_enabled:
            state["q_len"] = 1
        if q_lens is not None:
            state["mtp_verify_rows"] = n_phys
            state["mtp_verify_hidden"] = tuple(ctx["hidden"] for ctx in contexts)
        elif self.mtp_enabled:
            # Cycle0's plain target step also exports its final hidden rows:
            # the first real draft forward consumes them.
            state["mtp_verify_rows"] = rows
            state["mtp_verify_hidden"] = tuple(ctx["hidden"] for ctx in contexts)
        if self.mtp_enabled:
            state["mtp_cycle_index"] = self.mtp_cycle_index
            state["mtp_delivered_tokens"] = self.mtp_delivered
        graph = StepOperatorGraph(tuple(replace(n, attributes={**n.attributes, "source_component": COMPONENT,
            **({"scenario_model_type": model.model_type,
                "scenario_original_source_component": n.attributes["source_component"]
                    if "source_component" in n.attributes else None} if v41 else {}),
            "scenario_scheme": self.scheme, "scenario_gpu_count": self.gpu_count, "scenario_gpu_hardware_id": self.hardware_id,
            "scenario_gpu_compute_format": self.gpu_compute_format,
            "scenario_gpu_direct_link": self.gpu_direct_link,
            "microbatch_index": self.microbatch_index, "decode_step_index": index}) for n in graph.nodes), graph.edges)
        self.pending, self.step_index = True, index + 1
        return graph, state

    def _prepare_fpga_engram(self, contexts, layer, step):
        ops = tuple(ctx["layers"][layer].engram for ctx in contexts)
        table_index = ops[0].table_index
        tables = self.fpga_engram_tables[table_index]
        prefix = f"step-{step}:layer-{layer}:fpga-engram"
        participants = len(self.traces)
        records = tables[0].shape[1]
        counts = [[0] * participants for _ in self.traces]
        # Token values are symbolic in this scenario. Seed a distribution over
        # physical shards, one request for every n-gram column, with no hits
        # or deduplication assumed.
        owners = Random(f"{self.root_seed}:{self.microbatch_index}:{step}:{table_index}")
        requests = []
        for rank, ctx in enumerate(contexts):
            trace = ctx["trace"]
            lookups = ctx["ids"].shape[0] * ops[rank].local_heads
            hashes = ctx["engram_hashes"].narrow(1, table_index, 1).view_as_shape(ctx["ids"].shape[0], 24)
            node = _node(trace, prefix + ":pack-indices", OperatorType.ELEMENTWISE,
                {"elements": lookups}, "int32", "elementwise", {
                    "operation": "unary", "reads": 1, "writes": 1,
                    "scenario_engram_pack_bytes": 2 * lookups * 4})
            requests.append(trace.call(node, (hashes,), shape=(lookups, 1), dtype="int32"))
            for _ in range(lookups):
                counts[rank][self.gpu_count + owners.randrange(self.fpga_chips)] += 1
        incoming = tuple(sum(row[rank] for row in counts) for rank in range(participants))
        received, _, _ = _exchange(self.traces, tuple(requests), incoming,
            tuple(tuple(n * 4 for n in row) for row in counts), name=prefix + ":request",
            operation="engram_request", link=self.gpu_direct_link, output_dtype="int32")
        responses = []
        for offset, table in enumerate(tables):
            rank = self.gpu_count + offset
            if not incoming[rank]:
                continue
            trace = self.traces[rank]
            node = _node(trace, prefix + ":table-read", OperatorType.MEMCPY, {}, "uint8", None,
                {"scenario_fpga_engram_hbm_payload_bytes": incoming[rank] * records,
                 "scenario_fpga_engram_records": incoming[rank],
                 "scenario_fpga_engram_record_bytes": records})
            responses.append(trace.call(node, (table, received[rank]), shape=(incoming[rank], records), dtype="uint8"))
        outgoing = tuple(sum(row) for row in counts)
        returned, _, _ = _exchange(self.traces, tuple(responses), outgoing,
            tuple(tuple(counts[src][dst] * records for src in range(participants)) for dst in range(participants)),
            name=prefix + ":response", operation="engram_response", link=self.gpu_direct_link, output_dtype="uint8")
        for rank, eng in enumerate(ops):
            eng.prepare_external(returned[rank], contexts[rank]["engram_keep"])

    def _experts(self, inputs, routes, prefix):
        model, fpga = self.model, self.scheme == "dp8_fpga"
        tp2 = fpga and self.fpga_intra_card_tp2
        owners = self.traces[self.gpu_count:] if fpga else self.traces
        # EP residency: EP64 prices 384 experts across 64 chips (6 each);
        # TP2xEP32 prices the same total across 32 cards (12 per card,
        # split as 6-expert halves per chip by the intra-card TP2 launch).
        # Per-chip residency is the 6-expert equivalent in both placements,
        # so the capacity conclusion is unchanged. Both chips of a card
        # receive the same 12-expert dispatch slice; the intra-card TP2
        # launch splits each expert GEMM across the two chips.
        if tp2:
            width = model.num_experts // self.fpga_cards
            chip_expert_base = lambda owner: (owner // 2) * width
            owner_slice = lambda owner: (chip_expert_base(owner), chip_expert_base(owner) + width)
        else:
            width = model.num_experts // len(owners)
            owner_slice = lambda owner: (owner * width, (owner + 1) * width)
        # Verify steps pass per-row token ids so every physical row gets
        # its own routed assignments; ordinary steps use request ids.
        records = [tuple(sorted((expert, gpu, row) for gpu, (_, local, _) in enumerate(inputs)
            for row, token in enumerate(local) for expert in routes[token]
            if owner_slice(owner)[0] <= expert < owner_slice(owner)[1]))
            for owner in range(len(owners))]
        traffic = [[0] * len(self.traces) for _ in self.traces]
        packed = []
        for gpu, (x, local, weights) in enumerate(inputs):
            rows = tuple((row, expert) for row, token in enumerate(local) for expert in routes[token])
            packed.append(_gather(x.trace, prefix + ":dispatch-pack",
                tuple(x.narrow(0, row, 1) for row, _ in rows), len(rows), model.hidden_size))
            for row, expert in rows:
                target = (self.gpu_count if fpga else 0) + (
                    (expert // width) * 2 if tp2 else expert // width)
                if target != gpu:
                    traffic[gpu][target] += model.hidden_size * 2
        output_rows = ((0,) * self.gpu_count if fpga else ()) + tuple(len(r) for r in records)
        received, dispatch_id, dispatch_link = _exchange(self.traces, tuple(packed), output_rows, traffic,
            name=prefix + ":expert-dispatch", operation="routed_dispatch", link=self.gpu_direct_link,
            extra_attributes=(tp2_attributes(self, participants=True) if tp2 else None))
        expert_outputs = []
        intra_card = None
        if tp2:
            intra_card = [[] for _ in range(self.fpga_cards)]
        for owner, trace in enumerate(owners):
            rank = trace.rank
            x = received[rank]
            if x is None:
                continue
            name = prefix + ":expert-group"
            if fpga:
                x = _staging(trace, name + ":receive-ddr", x, "network_to_ddr", output_resource="ddr")
                x = _staging(trace, name + ":read-ddr", x, "ddr_to_buffer", output_resource="buffer")
            x = _gather(trace, name + ":pack-experts", (x,), len(records[owner]), model.hidden_size)
            counts = Counter(record[0] for record in records[owner])
            first, last = owner_slice(owner)
            row_counts = tuple(counts[e] for e in range(first, last) if counts[e])
            if tp2:
                # Intra-card TP2 expert GEMM: each chip computes half of the
                # gate_up output columns (no communication) and half of the
                # down_proj input contraction; down partial sums all-reduce
                # over the card's dedicated 100Gb/s inter-chip link.
                x = _mlp_tp2_split(trace, name, x, model.moe_intermediate_size,
                    row_counts, model.swiglu_limit)
                intra_card[owner // 2].append((x, x.shape[0]))
                continue
            x = _mlp(trace, name, x, model.moe_intermediate_size, row_counts, model.swiglu_limit)
            if fpga:
                x = _staging(trace, name + ":store-ddr", x, "hbm_to_ddr", output_resource="ddr")
                x = _staging(trace, name + ":send-ddr", x, "ddr_to_network", output_resource="buffer")
            expert_outputs.append(x)
        active_cards = None
        if tp2:
            active_cards = tuple(bool(intra_card[card]) for card in range(self.fpga_cards))
            expert_outputs, tp2_ar_ids = self._tp2_down_all_reduce(
                intra_card, prefix)
        reverse = tuple(tuple(traffic[j][i] for j in range(len(traffic))) for i in range(len(traffic)))
        combine_rows = tuple(len(local) * model.num_experts_per_tok for _, local, _ in inputs)
        returned, combine_id, combine_link = _exchange(self.traces, tuple(expert_outputs),
            combine_rows + ((0,) * self.fpga_chips if fpga else ()),
            reverse, name=prefix + ":expert-combine", operation="routed_combine", link=self.gpu_direct_link,
            extra_attributes=(tp2_attributes(self, participants=True) if tp2 else None))
        tp2_combine_link = combine_link if tp2 else None
        # TP2 intra-card all-reduce: cards that ran the all-reduce must
        # complete before the routed combine transfer consumes the expert
        # lanes. Idle cards contribute placeholder lanes directly and add
        # no ordering edge.
        if tp2:
            leader = self.traces[0]
            for ar_id in tp2_ar_ids:
                edge = OperatorEdge(ar_id, combine_id)
                if edge not in leader._edges:
                    leader._edges.append(edge)
        outputs = []
        for gpu, (x, local, weights) in enumerate(inputs):
            trace = x.trace
            lane_rows = len(local)
            node = _node(trace, prefix + ":weighted-merge", OperatorType.VECTOR,
                {"elements": lane_rows * model.hidden_size, "tokens": lane_rows, "hidden": model.hidden_size,
                    "experts": model.num_experts, "intermediate": model.moe_intermediate_size, "topk": 6},
                "bf16", "moe_sum", {"work_fraction": 1.0})
            outputs.append(trace.call(node, (returned[gpu], weights), shape=(lane_rows, model.hidden_size), dtype="bf16"))
        if tp2:
            return tuple(outputs), active_cards, tp2_combine_link
        return tuple(outputs)

    def _tp2_down_all_reduce(self, intra_card, prefix):
        """All-reduce down_proj partial sums over each card's two chips.

        The ring of two sends each chip's partial S bytes across the card's
        dedicated 100Gb/s inter-chip link once per direction; the collective
        is billed on the fpga-intra-card link, never the NIC. Idle pairs
        contribute a placeholder lane; every output carries this trace's
        own qualified all-reduce writer so the combine exchange resolves
        producers in the global leader's subgraph.
        Returns (expert_outputs, ar_node_ids).
        """
        expert_outputs = []
        ar_node_ids = []
        for card, partials in enumerate(intra_card):
            chip_ranks = (self.gpu_count + 2 * card, self.gpu_count + 2 * card + 1)
            traces = self.traces[chip_ranks[0]:chip_ranks[1] + 1]
            rows = max((rows for _, rows in partials), default=0)
            if not partials or rows == 0:
                # No routed work this cycle: materialize one placeholder
                # row per chip and forward it directly to the combine
                # exchange. The intra-card all-reduce is skipped (no
                # partial sums exist); the ordering edge in _experts
                # points at a real node only when the all-reduce ran.
                for li, trace in enumerate(traces):
                    zero = trace.tensor(
                        prefix + f":expert-group-tp2-card{card}:zero:{li}",
                        (1, self.model.hidden_size), "bf16")
                    # The idle-pair placeholder is a plain vector
                    # materialization: the FPGA vector service binds only
                    # unindexed gathers (index_count == 0); index_bytes
                    # stays positive for the contract validator.
                    zero_node = _node(trace,
                        prefix + f":expert-group-tp2-card{card}:zero-source:{li}",
                        OperatorType.VECTOR,
                        {"elements": self.model.hidden_size, "rows": 1,
                            "hidden": self.model.hidden_size, "tokens": 1},
                        "bf16", "gather",
                        {"gather_factor": 1, "index_count": 0, "index_bytes": 4,
                            "scattered": False, "materialized_output": True})
                    produced = trace.call(zero_node, (zero,),
                        shape=(1, self.model.hidden_size), dtype="bf16", out=zero)
                    # Non-pair-leader outputs must resolve in the global
                    # leader's combine subgraph: re-home the writer to the
                    # pair leader's qualified node.
                    if trace is not traces[0]:
                        produced = traces[0].tensor(
                            prefix + f":expert-group-tp2-card{card}:zero-lane:{li}",
                            (1, self.model.hidden_size), "bf16")
                        traces[0]._writers[produced.view.allocation_id] = traces[0].qualify(
                            prefix + f":expert-group-tp2-card{card}:zero-source:0")
                    expert_outputs.append(produced)
                continue
            # Both chips of the card hold the SAME n rows of partial sums
            # (each chip computed a half-width slice of every row). The
            # all-reduce therefore runs on n rows, never on sum(rows):
            # summing would double-count the shared batch and double the
            # physical bytes on the wire.
            partial_shapes = {part.shape for part, _ in partials}
            if len(partial_shapes) != 1:
                raise ValueError(
                    f"tp2 down all-reduce requires equal partial shapes, got {sorted(partial_shapes)}")
            total_rows = rows
            if any(part.shape[0] != total_rows for part, _ in partials):
                raise ValueError(
                    f"tp2 down all-reduce partial row mismatch: "
                    f"{[part.shape for part, _ in partials]} vs {total_rows}")
            # Ring of two: each direction carries S = n * hidden * 2 bytes
            # once. With equal shapes the guard above already fired, so
            # sum(rows) would be exactly 2n here; using it would double
            # the physical link traffic.
            bytes_per_direction = total_rows * self.model.hidden_size * 2
            traffic = [[0, bytes_per_direction], [bytes_per_direction, 0]]
            ar_extra = tp2_attributes(self, participants=False)
            ar_extra["scenario_tp2_partial_rows"] = total_rows
            _, ar_id, ar_link = _exchange(traces, tuple(part for part, _ in partials),
                (total_rows, total_rows), traffic,
                name=prefix + f":expert-group-tp2-card{card}:down-all-reduce",
                operation="intra_card_down_all_reduce",
                link="fpga-intra-card",
                extra_attributes=ar_extra)
            for li, trace in enumerate(traces):
                out = trace.tensor(
                    prefix + f":expert-group-tp2-card{card}:down-all-reduce:received:{li}",
                    (total_rows, self.model.hidden_size), "bf16")
                trace._writers[out.view.allocation_id] = ar_id
                expert_outputs.append(out)
            ar_node_ids.append(ar_id)
        return expert_outputs, ar_node_ids
