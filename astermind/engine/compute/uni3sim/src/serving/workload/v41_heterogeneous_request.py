"""Prompt, live-state handoff and autoregressive V4.1 decode steps."""

from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import DTYPE_BYTES
from .step_operator_graph import OperatorEdge, OperatorNode, OperatorType, StepOperatorGraph
from .v41_heterogeneous_experts import routed_decode, token_microbatches
from .v41_heterogeneous_gpu import GPUForward


class _Step:
    def __init__(self):
        self.nodes, self.edges = [], []

    def add(self, name, kind, pool, rank, shape, parents, *, variant=None, dtype="bf16", **attributes):
        self.nodes.append(OperatorNode(name, kind, pool, shape, dtype, variant, rank, attributes))
        self.edges.extend(OperatorEdge(parent, name) for parent in parents)
        return name

    def graph(self):
        return StepOperatorGraph(self.nodes, self.edges)


def pd_handoff_bytes(model, *, rows, prompt_tokens):
    """One compact replica per request, including the first sampled token.

    The decoder receives the live sliding window, completed compressed and
    indexer records, and the circular compressor state. It also needs the
    last prompt IDs for Engram's N-gram lookup. Padding is local. This is
    a packed transfer with no allocator padding or future decode capacity.
    """
    if (model.model_type != "deepseek_v41" or model.is_dspark_draft
            or any(type(value) is not int or value < 1 for value in (rows, prompt_tokens))
            or prompt_tokens > model.max_position_embeddings):
        raise ValueError("handoff requires V4.1 target, positive request count and valid prompt length")
    live = model.dsv4_cache_event_bytes(0, prompt_tokens)
    if live.denominator != 1:
        raise ValueError("packed V4.1 transfer must contain complete cache records")
    history = min(prompt_tokens, model.v41_semantics.engram_max_ngram_size - 1)
    return rows * (live.numerator + history * DTYPE_BYTES["int32"] + DTYPE_BYTES["int64"])


def prefill_graph(model, deployment, *, rows, context, group, seed):
    if (type(rows) is not int or rows < 1 or type(context) is not int
            or not 1 <= context <= model.max_position_embeddings or type(group) is not int or group < 0):
        raise ValueError("invalid prompt group, request count or context")
    step = _Step()
    # A rank-free source template has identical local operands on each TP worker.
    forward = GPUForward(step.add, model, deployment.worker_pools["prefill_gpu"], rank=None,
                         rows=rows, context=context, group=group)
    forward.embedding()
    for layer in range(model.num_hidden_layers):
        forward.prompt_layer(layer, seed)
    forward.sample()
    return step.graph()


def handoff_graph(model, deployment, *, lane_rows, prompt_tokens):
    step = _Step()
    prefill = deployment.worker_pools["prefill_gpu"]
    decode = deployment.worker_pools["decode_gpu"]
    if not 1 <= len(lane_rows) <= len(decode.ranks):
        raise ValueError("handoff requires one request group per active decode lane")
    for lane, rows in enumerate(lane_rows):
        size = pd_handoff_bytes(model, rows=rows, prompt_tokens=prompt_tokens)
        step.add(f"handoff-{lane}", OperatorType.PD_KV_TRANSFER, decode.name, decode.ranks[lane],
                 dict(bytes=size), (), dtype="uint8", source_rank=prefill.ranks[0],
                 destination_rank=decode.ranks[lane])
    return step.graph()


def decode_graph(model, deployment, *, batches, context, route_step, seed):
    step = _Step()
    pools = deployment.worker_pools
    dec = pools["decode_gpu"]
    concurrency = sum(map(len, batches))
    if (type(context) is not int or not 1 <= context <= model.max_position_embeddings
            or type(route_step) is not int or route_step < 0
            or batches != token_microbatches(concurrency, len(batches))):
        raise ValueError("invalid context, decode route step or token partition")
    lanes = {rank: GPUForward(step.add, model, dec, rank=rank,
        rows=len(range(i, concurrency, len(dec.ranks))), context=context, group=i)
        for i, rank in enumerate(dec.ranks[:concurrency])}
    for lane in lanes.values():
        lane.embedding()
    for layer in range(model.num_hidden_layers):
        routers = {rank: lane.route(layer) for rank, lane in lanes.items()}
        returns = routed_decode(step.add, model, pools, batches=batches, layer=layer,
                                route_step=route_step, seed=seed, routers=routers)
        for rank, lane in lanes.items():
            shared = lane.shared()
            lane.merge(shared, returns=returns[rank])
    for lane in lanes.values():
        lane.sample()
    return step.graph()
