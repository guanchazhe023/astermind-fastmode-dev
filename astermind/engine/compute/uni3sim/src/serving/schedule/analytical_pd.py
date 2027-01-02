"""Bounded, unchunked PD batches on the shared Serving event queue."""

from collections import deque

from astermind.engine.compute.uni3sim.src.serving.request_gen.closed_loop import ClosedLoopClients
from astermind.engine.compute.uni3sim.src.serving.request_gen.request_stream import RequestStream

from .backend_protocol import BackendConfig
from .multi_pool_engine import (
    HandoffDispatch,
    LeastQueuedTokensRouter,
    reserve_pd_handoff_destination,
    run_multi_pool_schedule,
)
from .schedule_step import BackendStep, ScheduleStep, ScheduledRequest


class _SequencePool:
    """One synchronous instance with a whole-sequence reservation per slot.

    The caller checks physical page capacity for all slots in advance. The
    analytical scheduler tracks ownership only. It neither allocates native
    pages nor identifies individual GPUs within the parallel instance.
    """

    def __init__(self, role, limit, prompt, outputs):
        prefill = role == "prefill"
        self.config = BackendConfig(role, role, limit * (prompt if prefill else 1),
            limit, num_kv_blocks=limit, kv_block_size_tokens=prompt if prefill else prompt + outputs - 1,
            scheduler_pipeline_depth=1)
        self.free = deque(range(limit))
        self.reserved = {}
        self.active = {}
        self.sequence = 0

    def reserve(self, request):
        key = request.request_id
        if key in self.reserved:
            raise RuntimeError("duplicate sequence reservation")
        if not self.free:
            return None
        self.reserved[key] = self.free.popleft()
        return self.reserved[key]

    def try_reserve_pd_destination(self, request):
        if not self.config.is_decode_only:
            raise ValueError("a PD copy requires a decode destination")
        return self.reserve(request)

    def release(self, key):
        self.free.append(self.reserved.pop(key))

    def add_request(self, request):
        key = request.request_id
        if key not in self.reserved or key in self.active:
            raise RuntimeError("PD admission requires one unused reservation")
        self.active[key] = (request, 0 if self.config.is_prefill_only else request.input_tokens)

    def has_work(self):
        return bool(self.active)

    def plan_step(self, virtual_time_s):
        role = self.config.role
        rows, finished, tokens = [], [], []
        for key, (request, prefix) in self.active.items():
            if self.config.is_prefill_only:
                rows.append(ScheduledRequest(key, role, request.input_tokens, 0, raw_model_output_tokens=1))
                tokens.extend(request.prompt_token_ids)
                finished.append(key)
            else:
                rows.append(ScheduledRequest(key, role, 0, 1, prefix, raw_model_output_tokens=1))
                index = prefix - request.input_tokens
                tokens.append(request.output_token_ids[index])
                if index + 2 == request.output_tokens:
                    finished.append(key)
        self.sequence += 1
        schedule = ScheduleStep(f"{role}:{self.sequence}", role, rows, finished, attention_kv_layout="mla")
        return BackendStep(schedule, generated_tokens={key: 1 for key in self.active},
            embedding_token_ids=tuple(tokens), embedding_token_source="vllm_explicit_request_token_ids")

    def complete_step(self, step, virtual_time_s):
        # A new arrival during execution is eligible only for the next step.
        for key in step.finished_request_ids:
            del self.active[key]
            if self.config.is_decode_only:
                self.release(key)
        for row in step.schedule.requests:
            if row.request_id in self.active:
                request, prefix = self.active[row.request_id]
                self.active[row.request_id] = (request, prefix + 1)
        return 0.0

    def close(self):
        if self.active or self.reserved:
            raise RuntimeError("undrained PD sequence reservations")


def run_analytical_pd(requests: RequestStream, *, batch_size, concurrency, step_duration, handoff):
    """Drive cold requests through a prefill and a decode instance.

    Use canonical arrivals or a fixed population of zero-think-time clients.
    The handoff callback receives the requests that obtained destination
    slots together and the dispatch time. It returns physical transfers by
    request ID. Each request waits for its own final lane before admission.
    """
    if not isinstance(requests, RequestStream):
        raise TypeError("analytical PD requires a RequestStream")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("PD batch_size must be a positive integer")
    if not callable(step_duration) or not callable(handoff):
        raise TypeError("PD requires both step and transfer callbacks")
    first = requests.requests[0]
    if (first.output_tokens < 2 or any(
            r.input_tokens != first.input_tokens or r.output_tokens != first.output_tokens
            or r.prefix_hit_tokens or r.private_prefix is not None
            or r.prompt_token_ids is None or r.output_token_ids is None or r.cache_namespace is not None
            for r in requests)):
        raise ValueError("analytical PD requires equal-length cold transcripts and at least two outputs")
    clients = None
    if concurrency is not None:
        if any(r.arrival_time_s != 0 for r in requests):
            raise ValueError("fixed concurrency and explicit arrival times are mutually exclusive")
        clients = ClosedLoopClients(requests, concurrency, successor_policy="next_request")

    pools = {name: _SequencePool(name, min(batch_size, len(requests)), first.input_tokens, first.output_tokens)
             for name in ("prefill", "decode")}
    router = LeastQueuedTokensRouter("analytical_pd", pools)
    issued = {}
    pending = deque()

    def route(request, now):
        issued[request.request_id] = request
        return router.route(request.request_id, "ingress_to_prefill", ("prefill",), request.input_tokens, now)

    def admit(name, request, now):
        pool = pools[name]
        if pool.config.is_prefill_only and pool.reserve(request) is None:
            return False
        pool.add_request(request)
        return True

    def complete(name, step, now):
        stage = "ingress_to_prefill" if name == "prefill" else "prefill_to_decode"
        for key in step.finished_request_ids:
            router.set_request_tokens(key, stage, 0, name)
            if name == "prefill":
                pending.append(issued.pop(key))
        # A full D pool backpressures completed prompts. Retry the same
        # head when a decode completion releases a destination slot.
        admitted = {}
        while pending:
            binding = reserve_pd_handoff_destination(router, pools, ("decode",), pending[0], "prefill", now)
            if binding is None:
                break
            request = pending.popleft()
            admitted[request.request_id] = (binding[0], request)
        if admitted:
            transfers = handoff(tuple(request for _, request in admitted.values()), now)
            if not isinstance(transfers, dict) or transfers.keys() != admitted.keys():
                raise ValueError("KV handoffs must cover exactly the reserved requests")
            for key, (decision, request) in admitted.items():
                yield HandoffDispatch(decision, request, transfers[key])

    def copied(source, key, now):
        pools[source].release(key)

    trace = run_multi_pool_schedule(pools, requests if clients is None else clients.initial_requests(),
        route, step_duration, {name: pool.config.scheduler_pipeline_depth for name, pool in pools.items()},
        on_completion=complete, closed_loop=clients, on_transfer_complete=copied,
        admit_request=admit, has_pending_handoffs=lambda: bool(pending))
    router.assert_drained()
    for pool in pools.values():
        pool.close()
    return trace, requests if clients is None else clients.effective_request_stream()
