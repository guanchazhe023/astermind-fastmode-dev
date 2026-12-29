"""Lower the pinned GLM-5.3 H200 Decode subgraph to changing quantities.

A width is instantiated online from dev, without a latency file. When all
cold-entry indexer objects fit in L2, every score row can be read back from
L2 and no dirty victim is evicted. The reduction below then gives the same
stage traffic as dsa_indexer_lru_traffic for q=1. Outside this domain the
caller runs dev's ordinary indexer, including the LRU simulator.
"""

from dataclasses import replace
from math import fsum

from src.kernel.predictors import sparse_attn_indexer as si
from src.kernel.memory_backend import _PREDICTION_MEMORY_CONTEXT


class DecodeAttention:
    def __init__(self, recipe):
        hw = self.hw = recipe.hw
        self.w = w = recipe.width
        self.si, self.index_repeat = recipe.attn[0]
        a = self.si.attributes
        if (
            self.si.variant != "dsa_indexer_decode"
            or self.si.shape["head_dim"] != 128
            or self.si.shape["num_query_heads"] != 32
            or a["topk_capacity"] != 2048
            or a["q_lens"] != (1,) * w
            or a["request_phases"] != ("decode",) * w
            or a["source_cost_model"] != "vllm_0_30_bounded_stage_roofline_v1"
            or a["source_tie_refinement_policy"] != "capacity_bound"
            or a["source_topk_route"]["route"] != "cooperative"
        ):
            raise ValueError("unsupported indexer")
        self.cluster = a["source_topk_route"]["cluster"]
        self.stride = ((a["source_max_model_len"] + 255) // 256) * 256
        self.launches = si._prepared_dsa_launches(self.si, hw)
        if tuple(self.launches) != ("scores", "select"):
            raise ValueError("unexpected stages")
        self.submit = [
            si.gpu_source_launch_timing(l, hw, self.si.variant, si.graph_replayed_launch(self.si))
            for l in self.launches.values()
        ]
        self.has_cold = a.get("packed_decode_cycle_weight_bytes_min", -1) >= hw.l2_size_bytes
        self.cache_capacity = hw.resource_by_role("l2_cache").size_bytes
        self.panels = {}
        self.in_domain = (
            self.si.hardware_id == hw.hardware_id == "nvidia_h200"
            and a["mathematical_program"] == "dsa_weighted_relu_topk_v1"
            and a["context_parallel_size"] == 1
            and hw.kernel_memory_model == "gpu_mshr"
            and hw.resource_by_role("l2_cache").traffic_filter == "lru"
            and 1 <= w <= 64
            and all(s.hardware_id == hw.hardware_id and s.variant == "dsa_sparse_decode"
                    and s.attributes["topk_capacity"] == 2048
                    and s.attributes["q_lens"] == (1,) * w
                    and s.attributes.get("packed_sparse_program") in
                    ("sm90_fp8_flattened", "sm90_fp8_native_decode")
                    and "reused_selection_kv_lens" not in s.attributes for s, _ in recipe.attn[1:])
        )
        self.constant_selection = self.selection((1,) * w)
        self.sparse = self.invariant_sparse(recipe) if self.in_domain else None
        self.fallbacks = 0

    def invariant_sparse(self, recipe):
        """Prove a constant branch within each region bounded by the exact TopK capacity.

        Across the two decode programs, valid rows enter as +656 read
        bytes in attention_main and +4 read bytes in index_remap.
        Native decode also writes 4 bytes per valid entry. The resulting
        demands remain monotone through the unsaturated region. All
        launches, fixed writes, CTA schedules, and compute floors stay fixed
        below saturation. Check each stage at both extremes of these
        monotone demands. A full first panel has its own dev floor.
        """
        w = self.w

        def bind(lengths):
            prices = []
            for s, mult in recipe.attn[1:]:
                if (
                    s.attributes["packed_sparse_program"] not in ("sm90_fp8_flattened", "sm90_fp8_native_decode")
                    or "reused_selection_kv_lens" in s.attributes
                    or s.attributes["q_lens"] != (1,) * w
                ):
                    raise ValueError("unsupported sparse program")
                shape = dict(s.shape, kv_len=max(lengths), topk=max(lengths))
                attrs = dict(s.attributes, kv_lens=lengths, selected_kv_lens=lengths)
                p = recipe.predict(replace(s, shape=shape, attributes=attrs))
                prices.append((p.t_total_s, dict(p.t_per_group)))
            return prices

        lo = bind((1,) * w)
        hi = bind((2048,) * (w - 1) + (2047,))
        if lo != hi:
            return None
        saturated = bind((2048,) * w)
        def weighted(prices):
            return fsum(p * m for (p, _), (_, m) in zip(prices, recipe.attn[1:], strict=True))

        return weighted(lo), weighted(saturated)

    def selection(self, kv):
        """Only cold metadata misses. Score and tie objects hit their own producer."""
        actions, _, reads, ties = si._dsa_decode_selection_actions(kv, 2048, self.stride, self.cluster)
        demand = si._indexer_demand()
        demand["compute_alu"] = sum(actions.values())
        metadata = 4 * self.w
        traffic = {
            "l2_read_bytes": 4 * reads + metadata + 8 * ties,
            "l2_write_bytes": 8192 * self.w + 8 * ties,
            "hbm_read_bytes": metadata,
            "hbm_write_bytes": 0,
            "read_miss_requested_bytes": metadata,
        }
        stage = {"stage": "select", "demand": demand, "memory_traffic": traffic}
        body = si._dsa_stage_body_ns(stage, self.hw, self.launches, include_decode_shared=True)
        floor = si._short_cooperative_row_floor_s(
            self.launches["select"], 2048, kv, self.hw, capacity_ties=True
        )
        dispatch, minimum = self.submit[1]
        return max(dispatch + max(body, 1e9 * floor) * 1e-9, minimum)

    def logits_floor(self, panels):
        # Each persistent worker sees the same splits and query loads for
        # all lengths inside the 256-key panels. This is the dev tile path.
        l = self.launches["scores"]
        program = ("decode", 32, (1,) * self.w, tuple(256 * x for x in panels))
        block, counts, loads = si._sm90_logits_worker_tiles(program, l.grid_size)
        displaced = self.has_cold and sum(panels) > 2 * self.w
        floor = si.sm90_mqa_logits_pipeline_ns(
            self.hw,
            l,
            heads=32,
            query_rows_per_tile=block,
            kv_panels_per_cta=counts,
            query_loads_per_cta=loads,
            displaced_kv=displaced,
        )
        if len(self.panels) >= 1024:
            self.panels.clear()
        self.panels[panels] = floor
        return floor

    def evaluate(self, kv):
        stages = self.components(kv)
        if stages is None:
            self.fallbacks += 1
            return None
        scores, selection, sparse = stages
        return self.index_repeat * (scores + selection) + sparse

    def components(self, kv):
        """See ATTENTION_AUDIT.md for the exact domain and monotonicity argument."""
        if (self.sparse is None or len(kv) != self.w or min(kv) < 1
                or max(kv) > self.si.attributes["source_max_model_len"]
                or si._COMPUTE_MODEL.get() != "two_step"
                or _PREDICTION_MEMORY_CONTEXT.get() is not None):
            return None
        panels = tuple((n + 255) // 256 for n in kv)
        read = 4228 * self.w + 132 * sum(kv)
        write = 1024 * sum(panels)
        # Conservative, includes one tie workspace for every row.
        if read + write + (4 + 8192 + 16384) * self.w > self.cache_capacity:
            return None
        floor = self.panels.get(panels)
        if floor is None:
            floor = self.logits_floor(panels)
        # Keep dev's directional bandwidth limits, response arithmetic and rounding.
        traffic = dict(l2_read_bytes=read, l2_write_bytes=write, hbm_read_bytes=read,
                       read_miss_requested_bytes=read, hbm_write_bytes=0)
        ns = si.source_stage_lru_memory_ns(si._indexer_demand(), self.hw, traffic)
        dispatch, minimum = self.submit[0]
        scores = max(dispatch + max(ns, floor) * 1e-9, minimum)
        selection = self.constant_selection if max(kv) <= 2048 else self.selection(kv)
        return scores, selection, self.sparse[int(min(kv) >= 2048)]
