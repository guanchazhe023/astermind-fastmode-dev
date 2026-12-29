"""Rebind full 8192-token chunks with one long prefill and zero or more decodes."""

from dataclasses import replace
from math import fsum
from time import perf_counter

from device import measured
from src.kernel.launch_config.select_launch_config import (
    select_bounded_dsa_indexer_recipe,
)
from src.serving.workload.traced_operators import _indexer_prefill_chunks
from update import Incremental, Recipe


def key(rows):
    # Canonical order is a prefix of single-token Decode and one long chunk.
    # The last Prefill chunk or any second Prefill remains a normal dev build.
    if (
        not rows
        or len(rows) > 64
        or rows[-1][0] != "prefill"
        or rows[-1][1] != 8193 - len(rows)
        or rows[-1][3]
        or rows[-1][4]
        or any(p != "decode" or q != 1 or not h or d != 0 or lg != 1 for p, q, h, d, lg in rows[:-1])
    ):
        return None
    return len(rows)


class Packed(Recipe):
    def fit(self, z, total_s, sample, path):
        self.train(z, total_s, sample, path)
        if self.ordered:
            self.path = path
            self.initial_time = self.path.checked(total_s, self.path.base)
        for i, (s, mult) in enumerate(self.attn):
            a = s.attributes
            if (
                a["q_lens"] != self.query
                or (i == 0 and a["request_phases"] != self.phases)
                or a["kv_lens"] != self.initial
                or s.shape["topk"] != 2048
            ):
                raise ValueError("dev packed layout changed")
            if i == 0:
                if a["source_prefill_chunks"] != _indexer_prefill_chunks(
                    self.query, self.initial, self.phases
                ):
                    raise ValueError("dev chunk policy changed")
            elif a["selected_kv_lens"] != tuple(min(h, 2048) for h in self.initial):
                raise ValueError("dev topk changed")
        self.metadata = next(
            z.predictions[c.call_id].t_per_group["schedule_metadata"]
            for c in z.physical_kernel_plan.calls
            if c.rank == 0 and c.call_id.endswith(":layer-0:attention:sparse")
        )

    def quote(self, rows, seq, check=False):
        start = perf_counter()
        kv = tuple(h + q for p, q, h, d, lg in rows)
        selected = tuple(min(h, 2048) for h in kv)
        attention = []
        attention_prices = []
        for i, (s, mult) in enumerate(self.attn):
            attrs = dict(s.attributes, kv_lens=kv)
            if i == 0:
                attrs["source_prefill_chunks"] = _indexer_prefill_chunks(self.query, kv, self.phases)
            else:
                attrs["selected_kv_lens"] = selected
            shape = dict(s.shape, kv_len=max(kv))
            launches = s.source_launches
            if i == 0:
                # Prefill KV-gather launch geometry depends on the full KV shape.
                launches = select_bounded_dsa_indexer_recipe(
                    s.hardware_id, s.variant, shape, attrs, self.hw
                )
            spec = replace(s, attributes=attrs, shape=shape, source_launches=launches)
            price = self.predict(spec)
            attention.append(mult * price.t_total_s)
            attention_prices.append(price.t_total_s)
            if i == 1:
                # This metadata belongs to one kernel per stage, regardless
                # of how many ordinary full-index layers share its price.
                metadata = price.t_per_group["schedule_metadata"]
                delta = metadata - self.metadata
                attention.append((self.device.pp - 21) * delta)
        at = perf_counter()
        hist = self.routing(seq)
        route = perf_counter()
        if check and any(
            h != tuple(c.kernel_spec.attributes["tokens_per_expert"])
            for h, (c, _, _) in zip(hist, self.moe, strict=True)
        ):
            raise ValueError("chunk routing mismatch")
        experts, calls = self.price_experts(hist)
        moe = fsum(m * price for (_, m, _), price in zip(self.moe, experts, strict=True))
        grouped = fsum((self.static, fsum(attention), moe))
        time = (
            self.path.checked(grouped, self.path.evaluate(*attention_prices, experts, metadata))
            if self.ordered
            else round(grouped * 1e12)
        )
        done = perf_counter()
        return {
            "kind": "update",
            "chunk": True,
            "seq": seq,
            "device_ps": time,
            "inside": done - start,
            "execute": done - start,
            "attn": at - start,
            "route": route - at,
            "moe": done - route,
            "hits": self.hits,
            "moe_entries": 0,
            "count": len(self.attn) + calls, "moe_calls": calls,
            "phases": {},
        }


class PackedIncremental(Incremental):
    def __init__(self, device, *, ordered=False):
        self.ordered = ordered
        super().__init__(device, "kernel")
        self.packed = {}
        self.offline_chunks = frozenset()

    def __call__(self, rows, seq):
        width = key(rows)
        if width is None:
            # A variable tail may change the critical branch. Only the
            # exact full-size, one-Prefill chunk has this ordered reduction.
            result = super().__call__(rows, seq)
            result.setdefault("source", "build-variable")
            return result
        if width in self.packed:
            result = self.packed[width].quote(rows, seq)
            result["source"] = "offline-chunk" if width in self.offline_chunks else "online-chunk"
            return result
        start = perf_counter()
        program = Packed(self.device, 8192, "state")
        program.ordered = self.ordered
        program.query = tuple(r[1] for r in rows)
        program.phases = tuple(r[0] for r in rows)
        program.initial = tuple(r[1] + r[2] for r in rows)
        m = measured(self.device, rows, seq, train=program.fit)
        if self.ordered:
            m["device_ps"] = program.initial_time
        bound = program.quote(rows, seq, check=True)
        if m["device_ps"] != bound["device_ps"]:
            raise ValueError(f"initial packed price mismatch {m} {bound}")
        self.packed[width] = program
        m.update(chunk=True, source="build-chunk", inside=perf_counter() - start)
        return m
