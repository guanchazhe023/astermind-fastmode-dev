"""Shared-layer GLM execution and request-owned sliding-window state."""
from dataclasses import dataclass

from .model_config import GLM_MOE_DSA_5_3_CONFIG_SHA256, ModelConfig


@dataclass(frozen=True)
class GLMH200ImplementationReferences:
    """Conditional operator models for the H200 TP8 eager FP8 loop scenario."""
    bf16_gemm_model: str
    fp8_expert_model: str
    norm_source_batch_invariant: bool

    def __post_init__(self):
        if (self.bf16_gemm_model != "tiled_reference" or self.fp8_expert_model != "triton_reference"
                or self.norm_source_batch_invariant is not False):
            raise ValueError("unsupported GLM H200 Midlayer reference selection")


@dataclass(frozen=True)
class GLMLoopConfig:
    first_layer: int
    num_layers: int
    iterations: int
    window_tokens: int
    config_sha256: str
    release_source_sha256: str
    h200_implementation_references: GLMH200ImplementationReferences | None = None

    def __post_init__(self):
        if (type(self.first_layer) is not int or self.first_layer < 0
                or type(self.num_layers) is not int or self.num_layers != 28
                or type(self.iterations) is not int or self.iterations != 2
                or type(self.window_tokens) is not int or self.window_tokens <= 0):
            raise ValueError("GLM loop requires 28 shared layers, two passes and a positive explicit window")
        if self.h200_implementation_references is not None and not isinstance(
                self.h200_implementation_references, GLMH200ImplementationReferences):
            raise ValueError("GLM H200 Midlayer references require the typed conditional specification")
        for digest in (self.config_sha256, self.release_source_sha256):
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError("GLM loop scenario requires lowercase SHA256 identities")

    @property
    def end_layer(self):
        return self.first_layer + self.num_layers

    def validate_model(self, model: ModelConfig):
        if (model.config_sha256 != GLM_MOE_DSA_5_3_CONFIG_SHA256
                or not 0 < self.first_layer < self.end_layer < model.num_hidden_layers
                or self.window_tokens > model.max_position_embeddings):
            raise ValueError("GLM loop geometry requires its pinned FP8 base and an interior loop")

    @staticmethod
    def validate_pool(pool):
        parallel = pool.parallel_plan.config
        if (pool.role != "colocated" or pool.hardware_id != "nvidia_h200"
                or len(pool.ranks) != 8 or parallel.tensor_parallel_size != 8 or parallel.pipeline_parallel_size != 1
                or parallel.enable_expert_parallel or not parallel.is_rank_local):
            raise NotImplementedError("conditional GLM loop requires colocated H200 TP8/EP-off/PP1/DP1/CP1/SP1")

    def window_ranges(self, q_lens, kv_lens):
        """Return the half-open union needed by the queries and the next step."""
        return tuple((max(0, kv - q + 1 - self.window_tokens), kv,
                      max(0, kv + 1 - self.window_tokens))
            for q, kv in zip(q_lens, kv_lens, strict=True))

    def retained_rows_per_rank(self, max_requests):
        return max_requests * (self.window_tokens - 1)

    def additional_residency(self, model, *, max_requests, max_batched_tokens):
        row_bytes = 2 * (model.kv_lora_rank + model.qk_rope_head_dim)
        index_owners = model.indexer_types[self.first_layer:self.end_layer].count("full")
        # The pre-loop producer, if shared, already owns the ordinary buffer.
        return {
            "window_bytes": self.num_layers * row_bytes * (
                self.retained_rows_per_rank(max_requests) + max_batched_tokens),
            "window_reference_span_bytes": max_batched_tokens * 2 * 4,
            "retained_index_bytes": index_owners * max_batched_tokens * model.index_topk * 4,
            "gate_weight_bytes": self.iterations * model.hidden_size * 2,
        }


class GLMLoopWindowState:
    """Request-owned logical cache retained only to its next query frontier."""

    def __init__(self, loop: GLMLoopConfig, *, max_requests: int, max_batched_tokens: int):
        self.loop = loop
        self.max_requests = max_requests
        self.max_rows = loop.retained_rows_per_rank(max_requests) + max_batched_tokens
        self.retained = {}
        self.peak_rows = 0
        self.write_rows = 0
        self.expired_rows = 0
        self.released_rows = 0

    def complete(self, schedule):
        for request_id in schedule.preempted_request_ids:
            if request_id in self.retained:
                begin, end = self.retained.pop(request_id)
                self.released_rows += end - begin
        active_rows = sum(end - begin for begin, end in self.retained.values())
        for request in schedule.requests:
            request_id = request.request_id
            previous = request.computed_tokens
            q = request.scheduled_tokens
            ((first, end, next_first),) = self.loop.window_ranges((q,), (previous + q,))
            if request_id in self.retained:
                if self.retained[request_id] != (first, previous):
                    raise ValueError("GLM loop window history disagrees with scheduled request progress")
            elif previous != 0:
                raise ValueError("GLM loop window prefix has no preceding write or modeled source")
            self.retained[request_id] = (next_first, end)
            self.write_rows += q
            self.expired_rows += next_first - first
            active_rows += q
        if active_rows > self.max_rows or len(self.retained) > self.max_requests:
            raise ValueError("GLM loop window usage exceeded its declared reservation")
        self.peak_rows = max(self.peak_rows, active_rows)
        for request_id in schedule.finished_request_ids:
            begin, end = self.retained.pop(request_id)
            self.released_rows += end - begin

    def finish(self):
        if self.retained or self.write_rows != self.expired_rows + self.released_rows:
            raise RuntimeError("GLM loop window allocations did not drain with their requests")
        return {
            "window_rows_per_layer_per_rank": {
                "capacity": self.max_rows, "peak_occupied": self.peak_rows,
                "written": self.write_rows, "expired": self.expired_rows,
                "released": self.released_rows, "final": 0,
            },
            "cache_lifecycle": "request_private_BF16_window_bound_to_synchronous_scheduler",
        }
