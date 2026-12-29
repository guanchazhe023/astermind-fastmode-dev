"""Commit only a strictly interior prefix. Speculation has no scheduler effects."""

from time import perf_counter as clock
from types import SimpleNamespace

from astermind.engine.cell_events import CellTokenOutput
from astermind.engine.clock import Time


class Probe:
    """Device service for one uncommitted step, consumed synchronously by raw_plan."""

    def __init__(self, seq, ids, h, offset, at, price):
        self.seq = seq + offset
        self.ids = tuple(ids)
        self.rows = [["decode", 1, n + offset, 0, 1] for n in h]
        self.at = at
        self.price = price
        self.prior_link = 0.0

    def take(self, seq, ids, rows, at):
        price, self.price = self.price, None
        if (seq, ids, rows, at) == (self.seq, self.ids, self.rows, self.at):
            return price
        return None


def advance(replay, now):
    start = clock()
    plan = replay.scheduler.span()
    if plan is None:
        return now
    ids, h, cap = plan
    scheduler = replay.scheduler
    w = replay.worker
    limit = replay.limit.ticks if replay.limit is not None else None
    until = getattr(replay.wire.frame, "until", None)
    if until is not None:
        limit = min(until.ticks, limit) if limit is not None else until.ticks
    begin = now.ticks
    width = len(ids)
    before_wire = clock()
    local, remote, hit, ring, flow = replay.wire.quote(width, width)
    quoted = clock()
    forward = getattr(replay, "reuse_probe", False)
    minimum = 1 if getattr(replay, "interior_step", False) else 2
    values = list(h.values())
    args = (
        values,
        replay.i,
        cap,
        (limit - begin - 1) // 10**6 if limit is not None else None,
        local + remote,
    )
    candidates = replay.client.vector(*args, True) if forward else replay.client.vector(*args)
    ready = clock()
    overflow = None
    if forward and candidates and candidates[-1].pop("over_budget", False):
        overflow = candidates.pop()
    count = len(candidates)
    total = sum(m["device_ps"] + local + remote for m in candidates) * 10**6
    if forward:
        # If the fast path requires two steps, let the native plan consume
        # the first quote when only one step fits. Otherwise defer the first
        # over-budget prediction, never its scheduler update.
        if count == 1 and minimum == 2:
            replay.probe = Probe(replay.i, ids, values, 0, begin, candidates[0])
        elif overflow is not None:
            replay.probe = Probe(replay.i, ids, values, count, begin + total, overflow)
    if count < minimum:
        if forward and replay.probe is not None:
            # No span record will charge this RPC.
            replay.probe.prior_link = ready - quoted
        return now
    if count > cap or (limit is not None and begin + total >= limit):
        raise RuntimeError("invalid grant")
    count_only = (
        getattr(replay, "count_outputs", False)
        and w._on_output is not None
        and w.group_outputs
        and w._on_output == w._token_output
        and all(w._progress[rid]["generated_tokens"] for rid in ids)
    )
    # Every check precedes the only mutation of live native state.
    scheduler.commit(count, Time.from_ticks(begin + total))
    if count == 1:
        replay.counts["interior_step"] += 1
    tick = begin
    for i, m in enumerate(candidates):
        tick += (m["device_ps"] + local + remote) * 10**6
        end = Time.from_ticks(tick)
        w.loop.now_s = end
        if replay.wire.frame is not None:
            replay.wire.frame.clear_finished()
        w.audit_device()
        if not count_only and w._on_output is not None:
            for rid in ids:
                generated = w._progress[rid]["generated_tokens"] + i
                w._on_output(CellTokenOutput(w.cell_id, rid, generated, 1, end, False))
    if count_only:
        # jiateng request_driver._publish_output reserves all original FIFO
        # tickets. Here the callbacks are counts only, their attempts cannot
        # change inside this grant, and the first and final tokens are outside.
        w.outputs.append(
            SimpleNamespace(
                produced_time_s=end,
                token_start=w._progress[ids[0]]["generated_tokens"],
                count_request_ids=list(ids),
                repetitions=count,
            )
        )
    w.active_ticks += total
    w.steps.count += count
    w.counts["batches"] += count
    w.counts["fast"] += count
    w.counts["load_samples"] += 2 * count
    w.tokens["decode"] += width * count
    duration = Time.from_ticks(total)
    for rid in ids:
        row = w._progress[rid]
        row["decode_active_s"] += duration
        row["generated_tokens"] += count
        row["last_token_s"] = end
    done = clock()
    if getattr(replay, "digest", None) is not None:
        replay.minimal(candidates, local, remote, hit, start, before_wire, quoted, ready, done)
        return end
    charged = sum(x["inside"] for x in candidates)
    for i, m in enumerate(candidates):
        price = (m["device_ps"] + local + remote) * 10**6
        q = [["decode", 1, n + i, 0, 1] for n in h.values()]
        m.update(
            rows=q,
            ids=ids,
            at=begin,
            duration=price,
            local_ps=local,
            remote_ps=remote,
            wire_hit=hit or i > 0,
            ring=ring if i == 0 else 0.0,
            flow=flow if i == 0 else 0.0,
            schedule=(before_wire - start) / count,
            input=0.0,
            link=m["inside"] + (ready - quoted - charged) / count,
            wire=(quoted - before_wire) / count,
            dag=0.0,
            finish=(done - ready) / count,
            done=begin + price,
            entry=start,
            decision="burst",
            grant=limit,
            kv_events=0,
            step_id=scheduler.prefix + str(replay.i),
            top=w._kv_bytes,
            elapsed=m["inside"] + (done - start - charged) / count,
            span=count,
            position=i,
            cap=cap,
        )
        replay.record(m)
        replay.i += 1
        begin += price
    return end
