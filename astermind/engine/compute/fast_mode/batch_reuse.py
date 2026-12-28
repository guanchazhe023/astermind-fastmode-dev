"""Bounded duration reuse after native scheduling, never scheduler state reuse."""
from collections import OrderedDict
from dataclasses import dataclass
from math import ceil

from astermind.engine.clock import Time
from ..cell_compute import TimedPlan


def _length_class(tokens, wide=False):
    """Keep short lengths exact and group nearby lengths within a binary range.

    A band spans less than 1/128 of its smallest length (1/32 if wide). Do not
    group a 128-token boundary with a partial tile, or grow across zero KV.
    """
    if tokens < 256 or tokens % 128 == 0:
        return tokens
    width = min(128, 1 << (tokens.bit_length() - (6 if wide else 8)))
    # Non-aligned values use negative keys so they cannot alias exact ones.
    return -(tokens // width * width)


def _signature(step, prefill, wide=False):
    if step is None:
        return None
    schedule = step.schedule
    if (not schedule.requests or schedule.preempted_request_ids
            or step.model_source_inputs is not None
            or step.embedding_token_source not in (None, "vllm_length_only_simulation")
            or (step.embedding_token_source is None and step.embedding_token_ids is not None)
            or any(e.action.value not in ("allocate", "release")
                   and not (prefill and e.action.value in ("hit", "miss") and e.tier == "hbm")
                   for e in step.kv_cache_events)):
        return None
    ids, lengths, prompt_rows = [], [], []
    for row in schedule.requests:
        if (row.data_parallel_rank or row.resumed_from_preemption or row.recomputed_tokens
                or row.prefix_replay_tokens or row.mtp_proposer_mode != "disabled"
                or row.mtp_proposed_tokens or row.mtp_proposer_tokens or row.mtp_verified_tokens
                or row.mtp_padding_tokens or row.mtp_next_proposed_tokens):
            return None
        emitted = step.generated_tokens.get(row.request_id)
        if row.phase == "prefill":
            if not prefill or row.scheduled_tokens <= 1 or emitted not in (0, 1):
                return None
            # Anonymous prompt rows can recur in different requests. Preserve
            # their positions, prior context and partial vs terminal chunk.
            prompt_rows.append((len(ids), _length_class(row.input_tokens, wide), row.output_tokens,
                                _length_class(row.computed_tokens),
                                row.scheduler_prefix_hit_tokens, row.trace_prefix_hit_tokens,
                                row.content_prefix_hit_tokens, emitted, row.raw_model_output_tokens))
            continue
        if row.phase != "decode" or row.scheduled_tokens != 1 or not row.computed_tokens or emitted != 1:
            return None
        ids.append(row.request_id)
        lengths.append(row.computed_tokens)
    common = schedule.pool_name, schedule.attention_kv_layout, step.embedding_token_source
    if prompt_rows:
        kind = "mixed" if ids else "prefill"
        return kind, (common, tuple(prompt_rows), len(ids)), tuple(lengths)
    if any(e.action.value in ("hit", "miss") for e in step.kv_cache_events):
        return None
    return "decode", (common, tuple(ids)), tuple(lengths)


@dataclass(slots=True)
class Anchor:
    key: tuple
    lengths: tuple
    frame: int
    duration: int
    operators: int
    window: int
    age: int = 0
    delay_profile: object | None = None
    checked_frame: int | None = None
    fence_margin: int = 0


@dataclass(slots=True)
class Measurement:
    step: object
    kind: str
    prior: Anchor | None
    key: tuple
    lengths: tuple
    start: int
    frame: int
    solves: int
    operators: int


class BatchReuse:
    """Cell-local timing table. Values only come from completed predictions."""

    PROMPT_CAPACITY = 64
    MIXED_KV_DELTA = 32

    def __init__(self, maximum, private, stats, *, prefill=False, table=False,
                 batch_width=4, kv_width=512, wide=False, routed=False):
        self.decode = OrderedDict() if table else None
        # Changing concurrency can activate more experts. Even in wide mode
        # permit at most a pair of adjacent counts, never override tighter caps.
        if routed:
            batch_width = min(batch_width, 2 if wide else 1)
            kv_width = min(kv_width, 512 if wide else 256)
        self.batch_width, self.kv_width = batch_width, kv_width
        self.wide, self.routed = wide, routed
        self.maximum = maximum
        self.prompts = OrderedDict() if prefill else None
        self.private = private
        self.stats = stats
        self.anchor = self.pending = self.replayed = None

    def _frame(self):
        net = self.private
        if net is None:
            return 0
        if net.runtime.tasks or net.runtime.active:
            return None
        if (getattr(net.runtime, "flows", None)
                or getattr(getattr(net.runtime, "isl", None), "usage", None)):
            return None
        return net.reuse_version if hasattr(net, "reuse_version") else net.state_version()

    def _decode_key(self, common, lengths):
        # Each row schedules exactly one token. Group homogeneous contexts
        # by count range. Preserve the histogram for heterogeneous batches.
        high = max(lengths)
        # Long contexts keep exact concurrency. Only widen KV for low fan-out.
        if len(lengths) > 8 or (high > 4096 and not self.wide):
            width = min(256, self.kv_width)
            return ("decode", common, "extended", tuple(sorted((n - 1) // width for n in lengths)), "local_hbm")
        bins = tuple((n - 1) // self.kv_width for n in lengths)
        if self.wide and (high > 4096 or (self.routed and high > 1024)):
            return ("decode", common, "long", tuple(sorted(bins)), "local_hbm")
        contexts = bins[:1] if min(bins) == max(bins) else tuple(sorted(bins))
        return ("decode", common, (len(lengths) - 1) // self.batch_width, contexts, "local_hbm")

    def _compatible(self, anchor, frame):
        if anchor.frame == frame or anchor.checked_frame == frame:
            return True
        net = self.private
        if (anchor.delay_profile is None or net.delay_profile is None
                or not anchor.delay_profile.accepts(net.delay_profile, net.latency_tolerance)):
            return False
        # Check once per entry per revision. Never advance the measured baseline.
        anchor.checked_frame = frame
        anchor.fence_margin = ceil(anchor.duration * net.latency_tolerance)
        return True

    def _take_prompt(self, key, lengths, frame):
        # Keep distinct Decode contexts for the same prompt. A single slot
        # would thrash when short and long contexts alternate. Only search
        # the bounded LRU on a Mixed miss, never on the Decode hot path.
        exact = (key, lengths)
        anchor = self.prompts.pop(exact, None)
        if anchor is not None or not lengths:
            return anchor
        for candidate in reversed(self.prompts):
            shape, prior = candidate
            if shape != key or not self._compatible(self.prompts[candidate], frame):
                continue
            if all(abs(k - base) <= max(self.MIXED_KV_DELTA, min(k, base) // 128)
                   for k, base in zip(lengths, prior, strict=True)):
                return self.prompts.pop(candidate)
        return None

    def lookup(self, step, now):
        anchor, self.anchor = self.anchor, None
        self.pending = self.replayed = None
        signature = _signature(step, self.prompts is not None, self.wide)
        frame = self._frame()
        if signature is None or frame is None:
            return None
        kind, key, lengths = signature
        net = self.private
        if kind == "decode" and self.decode is not None:
            key = self._decode_key(key[0], lengths)
            anchor = self.decode.pop(key, None)
            matches = anchor is not None
        elif kind == "decode":
            if self.maximum <= 1:
                return None
            matches = (anchor is not None and anchor.key == key
                       and all(k == base + anchor.age + 1
                               for k, base in zip(lengths, anchor.lengths, strict=True)))
        else:
            # Pop until successful completion. A failed or interrupted hit
            # must not leave an entry for this shape behind.
            anchor = self._take_prompt(key, lengths, frame)
            matches = anchor is not None
        if matches and self._compatible(anchor, frame):
            if (kind == "decode" and self.decode is not None) or anchor.age + 1 < anchor.window:
                finish = now.ticks + anchor.duration + anchor.fence_margin
                if net is None or all(fence is None or finish < fence.ticks
                                      for fence in (net.until, net.end)):
                    self.replayed = step, kind, anchor
                    return TimedPlan({}, (), None, dict(duration=Time.from_ticks(anchor.duration),
                                                         offsets={}, whole_cell=True))
                self.stats[kind + "_reuse_fences"] += 1
                return None
            self.stats[kind + "_reuse_checks"] += 1
        else:
            anchor = None
        # Record only a successful, uninterrupted real prediction. In a
        # multi-satellite Cell require the idle-frame ISL solver's proof.
        self.pending = Measurement(step, kind, anchor, key, lengths, now.ticks, frame,
                                   net.reuses if net else 0, net.operators if net else 0)
        self.stats[kind + "_reuse_predictions"] += 1
        return None

    def _remember(self, kind, anchor):
        if kind == "decode" and self.decode is not None:
            self.decode[anchor.key] = anchor
            if len(self.decode) > 1024:
                self.decode.popitem(last=False)
                self.stats["decode_reuse_evictions"] += 1
        elif kind == "decode":
            self.anchor = anchor
        else:
            self.prompts[anchor.key, anchor.lengths] = anchor
            if len(self.prompts) > self.PROMPT_CAPACITY:
                self.prompts.popitem(last=False)

    def completed(self, step, end):
        replayed, self.replayed = self.replayed, None
        if replayed is not None:
            source, kind, anchor = replayed
            if source is step:
                self.stats[kind + "_reuse_hits"] += 1
                if anchor.checked_frame is not None:
                    self.stats[kind + "_reuse_latency_hits"] += 1
                self.stats[kind + "_reuse_isl_operators"] += anchor.operators
                anchor.age += 1
                self._remember(kind, anchor)
            return
        pending, self.pending = self.pending, None
        if pending is None or pending.step is not step:
            return
        net = self.private
        elapsed = end.ticks - pending.start
        if (elapsed <= 0 or self._frame() != pending.frame
                or (net is not None and net.reuses != pending.solves + 1)):
            return
        maximum = self.maximum if pending.kind == "decode" else 32
        window = min(32, maximum)
        prior = pending.prior
        if prior is not None:
            # Compare independently measured endpoints, never cached values.
            # Drift is a warning signal, not a bound on intermediate errors.
            drift = abs(elapsed - prior.duration)
            if drift * 200 <= elapsed:
                window = min(maximum, 2 * prior.window)
            elif drift * 50 <= elapsed:
                window = max(2, prior.window // 2)
            else:
                window = 1
                self.stats[pending.kind + "_reuse_resets"] += 1
        self._remember(pending.kind, Anchor(
            pending.key, pending.lengths, pending.frame, elapsed,
            net.operators - pending.operators if net else 0, window,
            delay_profile=getattr(net, "delay_profile", None)))
