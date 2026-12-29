"""Rebind full 8192-token chunks with one long prefill and zero or more decodes."""

from dataclasses import replace
from math import fsum
from time import perf_counter

from device import measured
from ordered import metadata_cost
from src.kernel.launch_config.select_launch_config import (
    select_bounded_dsa_indexer_recipe,
    source_launch_function,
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


def extent(values, slot, split):
    if not split or slot == 0:
        return values
    return values[:-1] if slot in (1, 2) else values[-1:]


class Packed(Recipe):
    def fit(self, z, total_s):
        self.train(z, total_s)
        if self.ordered and not getattr(self.device, "project", False):
            from ordered import OrderedSum

            self.path = OrderedSum(self.device, z)
            self.initial_time = self.path.checked(total_s, self.path.base)
        # Narrow TP layouts may issue one sparse kernel for Decode and
        # a separate BF16-converted Prefill kernel. Bind both from dev.
        self.split = self.attn[1][0].attributes["q_lens"] != self.query
        if self.split:
            for layer, mult in ((0, 21), (1, 57)):
                suffix = f":layer-{layer}:attention:sparse:1"
                (call,) = [
                    c for c in z.physical_kernel_plan.calls if c.rank == 0 and c.call_id.endswith(suffix)
                ]
                spec = call.kernel_spec
                if spec.attributes.get("packed_sparse_program") != "sm90_fp8_bf16_prefill":
                    raise ValueError("unsupported split-prefill kernel")
                self.attn.append((spec, mult))
                self.static -= mult * z.predictions[call.call_id].t_total_s
        for i, (s, mult) in enumerate(self.attn):
            a = s.attributes
            context = extent(self.initial, i, self.split)
            if (
                a["q_lens"] != extent(self.query, i, self.split)
                or (i == 0 and a["request_phases"] != self.phases)
                or a["kv_lens"] != context
                or s.shape["topk"] != min(max(context), 2048)
            ):
                raise ValueError("dev packed layout changed")
            if i == 0:
                if a["source_prefill_chunks"] != _indexer_prefill_chunks(
                    self.query, self.initial, self.phases
                ):
                    raise ValueError("dev chunk policy changed")
            elif a["selected_kv_lens"] != tuple(min(h, 2048) for h in context):
                raise ValueError("dev topk changed")
        self.metadata = next(
            metadata_cost(c.kernel_spec, z.predictions[c.call_id])
            for c in z.physical_kernel_plan.calls
            if c.rank == 0 and c.call_id.endswith(":layer-0:attention:sparse")
        )

    def quote(self, rows, seq, check=False):
        start = perf_counter()
        lengths = tuple(h + q for p, q, h, d, lg in rows)
        attention = []
        attention_prices = []
        for i, (s, mult) in enumerate(self.attn):
            kv = extent(lengths, i, self.split)
            selected = tuple(min(h, 2048) for h in kv)
            attrs = dict(s.attributes, kv_lens=kv)
            if i == 0:
                attrs["source_prefill_chunks"] = _indexer_prefill_chunks(self.query, kv, self.phases)
            else:
                attrs["selected_kv_lens"] = selected
            shape = dict(s.shape, kv_len=max(kv), topk=max(selected))
            launches = s.source_launches
            if i == 0:
                # Prefill KV-gather launch geometry depends on the full KV shape.
                launches = select_bounded_dsa_indexer_recipe(s.hardware_id, s.variant, shape, attrs, self.hw)
            elif attrs.get("packed_sparse_program") == "sm90_fp8_bf16_prefill":
                selector = source_launch_function(s.hardware_id, "select_packed_glm_sparse_recipe")
                launches = selector(shape, s.dtype, s.variant, attrs, self.hw)
            spec = replace(s, attributes=attrs, shape=shape, source_launches=launches)
            price = self.predict(spec)
            attention.append(mult * price.t_total_s)
            attention_prices.append(price.t_total_s)
            if i == 1:
                # This metadata belongs to one kernel per stage, regardless
                # of how many ordinary full-index layers share its price.
                delta = metadata_cost(spec, price) - self.metadata
                if self.ordered:
                    self.path.metadata = metadata_cost(spec, price)
                attention.append((self.device.pp - 21) * delta)
        if self.split:
            self.path.split = tuple(attention_prices[3:])
            del attention_prices[3:]
        at = perf_counter()
        hist = [self.histogram(seq, c.rank) for c, _, _ in self.moe]
        route = perf_counter()
        if check and any(
            h != tuple(c.kernel_spec.attributes["tokens_per_expert"])
            for h, (c, _, _) in zip(hist, self.moe, strict=True)
        ):
            raise ValueError("chunk routing mismatch")
        experts = [self.expert(c, flag, h) for (c, m, flag), h in zip(self.moe, hist, strict=True)]
        moe = fsum(m * price for (_, m, _), price in zip(self.moe, experts, strict=True))
        grouped = fsum((self.static, fsum(attention), moe))
        time = (
            self.path.checked(grouped, self.path.evaluate(*attention_prices, experts))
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
            "moe_entries": len(self.experts),
            "count": len(self.attn) + len(self.moe),
            "phases": {},
        }


class PackedIncremental(Incremental):
    def __init__(self, device, *, ordered=False):
        self.ordered = ordered
        super().__init__(device, "kernel")
        self.packed = {}

    def __call__(self, rows, seq):
        width = key(rows)
        if width is None:
            # A variable tail may change the critical branch. Only the
            # exact full-size, one-Prefill chunk has this ordered reduction.
            return super().__call__(rows, seq)
        if width in self.packed:
            return self.packed[width].quote(rows, seq)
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
        m.update(chunk=True, inside=perf_counter() - start)
        return m
