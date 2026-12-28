"""A private Cell can consume its own scheduler output without a wire record.

Enter after an ordinary committed step with a stable synchronous running
set. There must be no queued admission or public event inside the grant.
Unobserved stable steps in one KV reservation can share feedback. A change of
native decision returns the *issued* decision with the old page mirrors
intact. Any change of physical supply stops before issuing the next step.
"""
from time import perf_counter

from astermind.engine.clock import Time
from .native_cell_storage import _single_decode
from .fast_mode.cell_isl import finish_ordered
from .cell_compute import TimedPlan


def _column_span(prices, n, stop, end, limit, local, duration):
    """Sum exact per-history tick prices under the *same* physical supply.

    No interpolation across histories. The local column includes integer
    rounding, the remaining wire and input terms are constant in this frame.
    """
    key, graph, wire, base, points, linear = local
    fixed = duration - base
    i = n + 1
    while i < stop:
        row = prices[i]
        if row is None or row[1] is not graph or row[2] != wire:
            break
        next_end = end + (duration if row[3] == base else row[3] + fixed)
        if limit is not None and next_end >= limit:
            break
        end = next_end
        points += row[4]
        linear += row[5]
        i += 1
    return i - n, end, points, linear


def run_ready(worker, rows, rid, request, *, prepare_boundary=False):
    c = rows.control
    scheduler = c.scheduler
    graphs = worker.backend.compute.table_graphs
    frame = graphs.local_frame
    loop = worker.loop
    spec = c._requests[rid]
    n = request.num_computed_tokens
    if (request.request_id != rid or n != c._computed_high_watermark[rid]
            or request.status.name != "RUNNING" or type(n) is not int
            or n < spec.input_tokens or request.num_tokens != n + 1
            or request.num_output_placeholders or request.spec_token_ids
            or request.num_tokens != spec.input_tokens + len(request.output_token_ids)
            or c._prefix_replay_active[rid] or rows.layout != graphs.layout
            or frame is None or frame.runtime.tasks or frame.runtime.active
            or frame.runtime.flows or frame.runtime.isl.usage
            or loop.next_at is not None or worker._pause()):
        return None
    inputs = getattr(frame, "input_prices", None)
    prefix = None
    if inputs is not None:
        prefix = inputs.get(1)
        if prefix is None or not frame.input_idle():
            return None
    # The last decode is always observable and must use normal completion.
    stop = min(spec.input_tokens + spec.output_tokens - 2, c.scheduler_config.max_model_len - 1)
    if n >= stop:
        return None
    limit = min((t.ticks for t in (worker._grant_limit, frame.until, frame.end)
                 if t is not None), default=None)
    progress = worker._progress[rid]
    started = now = loop.now_s.ticks
    first = n
    stats = {}
    prices = graphs.local_prices
    priced = 0
    windows = tuple(zip(rows.pages[rid], rows.block_maps, strict=True))
    reserved = getattr(rows, "reserved", None)
    stable_until = reserved.end(rid, windows, stop) if reserved else -1
    unchanged = 0
    before_subsets = reserved.subsets if reserved else 0
    schedule = scheduler.schedule
    update = scheduler.update_from_output
    observer = worker.on_native_step
    stable = getattr(rows, "stable", None)
    offered = stable.prepare((rid,)) if stable is not None else None
    burst = observer is None and offered is not None and stable.can_burst(rows)
    projected = 0
    releases, adds = ([], []) if observer is not None else (None, None)
    issue = None
    prediction_wall = 0.
    boundary = None
    while n < stop:
        start = perf_counter()
        local = prices[n] if n < len(prices) else None
        if local is not None:
            key, graph, wire, base, point, linear = local
            entry = stats.get(key)
            if entry is None:
                recipe = graphs.ordered_source(graph)
                if recipe is None:
                    break
                cost = sum(recipe.remote[i] * k for i, k in wire)
                entry = stats[key] = [graph, recipe, 0, 0, 0, cost]
            duration = base + entry[5]
        else:
            graph = graphs.unit_graph(n)
            if graph is None:
                break
            key = id(graph)
            entry = stats.get(key)
            if entry is None:
                recipe = graphs.ordered_source(graph)
                if recipe is None:
                    break
                entry = stats[key] = [graph, recipe, 0, 0, 0, None]
            evaluated = graph.path_program.evaluate(entry[1], n)
            if evaluated is None:
                break
            duration, point, linear = evaluated
        if prefix is not None:
            duration += prefix.ticks
        end = now + duration
        crossing = limit is not None and end >= limit
        if crossing:
            # The ordinary driver would now issue this same batch. Its
            # completion must stay in the queue, including on exact ties.
            # A physical frame crossing needs the live communication path.
            if (not prepare_boundary or now >= limit
                    or (frame.until is not None and end >= frame.until.ticks)
                    or (frame.end is not None and end >= frame.end.ticks)):
                break
            releases, adds = [], []
        changed = None
        reuse = n < stable_until
        if (burst and local is not None and n + 1 < stable_until and not crossing):
            count, end, point, linear = _column_span(
                prices, n, min(stable_until, stop, len(prices)), end, limit, local, duration)
            if count > 1:
                prediction_wall += perf_counter() - start
                stable.commit(rows, count)
                projected += count
                unchanged += count
                priced += count
                n += count
                now = end
                entry[2] += count
                entry[3] += point
                entry[4] += linear
                if prefix is not None:
                    prefix.charge(frame, count)
                frame.operators += entry[1].count * count
                frame.reuses += count
                # clear_finished exposes the last logical batch size.
                frame.previous = frame.operators - entry[1].count - int(prefix is not None)
                frame.clear_finished()
                worker.audit_device()
                graphs.stats["merged_decode_steps"] += count
                graphs.stats["merged_decode_runs"] += 1
                continue
        prediction_wall += perf_counter() - start
        if reuse and offered is not None and not crossing:
            native = stable.issue(offered)
            projected += 1
        elif reuse or (reserved is not None and n == stable_until and reserved.due
                       and reserved.due != reserved.all_groups):
            native = reserved.issue(scheduler, schedule, request, n)
            reuse = reserved.used
            changed = reserved.changed
        else:
            native = schedule()
        cached = native.scheduled_cached_reqs
        if (native.preempted_req_ids or native.scheduled_new_reqs or cached.resumed_req_ids
                or native.scheduled_spec_decode_tokens or native.scheduled_encoder_inputs
                or len(native.num_scheduled_tokens) != 1 or native.num_scheduled_tokens.get(rid) != 1
                or type(native.num_scheduled_tokens[rid]) is not int
                or len(cached.req_ids) != 1 or cached.req_ids[0] != rid
                or native.total_num_scheduled_tokens != 1 or request.num_computed_tokens != n + 1
                or request.status.name != "RUNNING" or scheduler.requests.get(rid) is not request):
            issue = native, n
            break
        delta = 0
        if reuse:
            unchanged += 1
        else:
            if changed is not None:
                for index in changed:
                    window, mapping = windows[index]
                    delta += window.update(rid, mapping[rid], releases, adds)
                if not crossing:
                    stable_until = reserved.renew(rid, windows, stop)
            else:
                for window, mapping in windows:
                    delta += window.update(rid, mapping[rid], releases, adds)
                if reserved is not None and not crossing:
                    stable_until = reserved.end(rid, windows, stop)
        if crossing:
            # Expose the full native step to ServingScheduler. Neither the
            # output nor the KV deltas are committed by this private loop.
            step = rows.make_step(native, (_single_decode(rid, n),), releases + adds)
            c._pending.append((step, native))
            c._computed_high_watermark[rid] = n + 1
            c._step_index += 1
            rows.current = step
            boundary = graph, entry[1], duration, point, linear
            break
        if delta:
            worker._kv_bytes += delta
            if not 0 <= worker._kv_bytes <= worker._kv_capacity:
                raise RuntimeError("KV event accounting exceeds the configured capacity")
            worker.peak = max(worker.peak, worker._kv_bytes)
        if observer is not None:
            step = rows.make_step(native, (_single_decode(rid, n),), releases + adds)
            releases.clear()
            adds.clear()
        # Mutable feedback belongs to this vLLM invocation alone.
        feedback = rows.runner(req_ids=[rid], req_id_to_index={rid: 0},
                               sampled_token_ids=[[rows.dummy]], logprobs=None,
                               prompt_logprobs_dict={}, pooler_output=[])
        results = update(native, feedback)
        emitted = False
        for client in results.values():
            for output in client.outputs:
                if (emitted or output.request_id != rid or output.finish_reason is not None
                        or len(output.new_token_ids) != 1):
                    raise RuntimeError("unexpected stable decode output")
                emitted = True
        n += 1
        if (not emitted or request.num_computed_tokens != n or request.num_tokens != n + 1
                or request.num_output_placeholders or request.spec_token_ids
                or scheduler.requests.get(rid) is not request):
            raise RuntimeError("native continuation lost its pending request")
        c._step_index += 1
        c._computed_high_watermark[rid] = n
        priced += local is not None
        entry[2] += 1
        entry[3] += point
        entry[4] += linear
        if prefix is not None:
            prefix.charge(frame)
        frame.operators += entry[1].count
        frame.reuses += 1
        frame.clear_finished()
        worker.audit_device()
        now = end
        if observer is not None:
            loop.now_s = Time.from_ticks(now)
            observer(step)
            if offered is not None:
                # An observer ends the proof, even if it only logs the step.
                # Revalidate before issuing another projected decision.
                if request.num_computed_tokens != n or scheduler.requests.get(rid) is not request:
                    break
                offered = stable.prepare((rid,))
                if offered is None:
                    break
                stable_until = reserved.end(rid, windows, stop)

    batch_count = n - first
    if reserved and reserved.subsets > before_subsets:
        graphs.stats["projected_slot_steps"] += reserved.subsets - before_subsets
    if projected:
        graphs.stats["stable_decode_steps"] += projected
    if unchanged:
        graphs.stats["resident_slot_steps"] += unchanged
    if batch_count:
        # Each logical batch retains its exact contribution to elapsed time.
        loop.now_s = Time.from_ticks(now)
        worker.active_ticks += now - started
        worker.steps.count += batch_count
        worker.counts["load_samples"] += 2 * batch_count
        worker.counts["batches"] += batch_count
        worker.counts["detail"] += batch_count
        worker.tokens["decode"] += batch_count
        progress["decode_active_s"] += Time.from_ticks(now - started)
        progress["generated_tokens"] += batch_count
        progress["last_token_s"] = loop.now_s
        tracker = graphs.stats
        tracker["local_column_steps"] += priced
        for graph, recipe, count, point, linear, _ in stats.values():
            if count:
                graphs.record_path(graph, recipe, count, point, linear, rows.pool)
                tracker["graph_slots"] += len(graph.kernels) * count
        for name in ("startup_graph_hits", "decode_graph_hits", "compact_decode_rows",
                     "direct_table_steps", "private_decode_steps"):
            tracker[name] += batch_count
        graphs.execution._phase_wall_time_s["kernel_prediction"] += prediction_wall
    if boundary is not None:
        graph, recipe, duration, point, linear = boundary
        # This is a price for the decision just issued. It is consumed
        # immediately, never looked up on a later scheduler call.
        if frame._finish(duration, recipe.count) is None:
            raise RuntimeError("physical supply changed within a native decision")
        if prefix is not None:
            prefix.charge(frame)
        graphs.record_path(graph, recipe, 1, point, linear, rows.pool)
        tracker = graphs.stats
        tracker["graph_slots"] += len(graph.kernels)
        for name in ("startup_graph_hits", "decode_graph_hits", "compact_decode_rows",
                     "issued_boundary_steps"):
            tracker[name] += 1
        rows.boundary_plan = TimedPlan({}, (), None,
            dict(duration=Time.from_ticks(duration), ordered_path=True))
    return issue


def run_group(worker, rows, computed):
    """Process a steady set of synchronous Decode rows under one grant.

    Issue before quoting unless the running set and pages are guaranteed.
    Inside such a span keep per-step route draws and prices, flushing all
    prior feedback before any observable decision or materialization.
    """
    c = rows.control
    sched = c.scheduler
    graphs = worker.backend.compute.table_graphs
    frame = graphs.local_frame
    loop = worker.loop
    if (frame is None or not graphs.multi_decode or rows.layout != graphs.layout
            or frame.runtime.tasks or frame.runtime.active or frame.runtime.flows
            or frame.runtime.isl.usage or loop.next_at is not None or worker._pause()):
        return rows.issue_step(computed, rows.pages)
    ids = rows.seed
    progress = tuple(worker._progress[rid] for rid in ids)
    if any(not item["generated_tokens"] for item in progress):
        return rows.issue_step(computed, rows.pages)
    budget = min(min(c._requests[rid].output_tokens - len(req.output_token_ids) - 1,
                     c.scheduler_config.max_model_len - computed[rid] - 1)
                 for rid, req in zip(ids, sched.running, strict=True))
    limit = worker._grant_limit
    observed = worker.on_native_step is not None
    stats = graphs.stats
    first = loop.now_s.ticks
    completed = 0
    pending = {}
    prediction_wall = 0.
    result = NotImplemented

    def publish(graph, recipe, constant, n, points, interpolated):
        graphs.record_path(graph, recipe, n, points, interpolated, rows.pool, routed=constant)
        if constant is not None:
            stats["routed_column_steps"] += n
        stats["startup_graph_hits"] += n
        stats["decode_graph_hits"] += n
        stats["multi_decode_steps"] += n
        stats["graph_slots"] += n * len(graph.kernels)

    def advance(count, ticks):
        duration = Time.from_ticks(ticks)
        worker.active_ticks += ticks
        worker.steps.count += count
        worker.counts["batches"] += count
        worker.counts["detail"] += count
        worker.counts["load_samples"] += 2 * count
        for item in progress:
            item["decode_active_s"] += duration

    # A reservation is only valid inside this synchronous continuation.
    # Any grant boundary, native observer or change of rows forces a rescan.
    deadlines = None if observed else {}
    stable = getattr(rows, "stable", None)
    offered = stable.prepare(ids) if stable is not None else None
    burst = not observed and offered is not None and stable.can_burst(rows)
    buffered = 0

    def flush():
        nonlocal buffered
        if buffered:
            stable.commit(rows, buffered)
            if buffered > 1:
                stats["merged_decode_steps"] += buffered
                stats["merged_decode_runs"] += 1
            buffered = 0

    for _ in range(budget):
        if observed and offered is not None:
            # Re-evaluate the whole proof at any external observation.
            offered = stable.prepare(ids)
            ready = offered is not None and all(
                n < rows.reserved.end(rid, zip(rows.pages[rid], rows.block_maps, strict=True),
                                      sched.max_model_len)
                for rid, n in computed.items())
        else:
            ready = (offered is not None and len(deadlines) == len(ids)
                     and all(n < deadlines[rid][0] for rid, n in computed.items()))
        defer = ready and burst
        if not defer and buffered:
            flush()
        if ready:
            if not defer:
                native = stable.issue(offered)
                resident, changes = native.num_scheduled_tokens, None
            stats["stable_decode_steps"] += 1
            stats["resident_slot_steps"] += len(ids)
        else:
            native, resident, changes = rows.issue(computed, rows.pages, deadlines)
            if resident is None:
                result = rows._fallback(native, computed, rows.pages)
                break
        started = perf_counter()
        quote = graphs.group_quote(computed, rows.prefix + str(c._step_index + buffered))
        elapsed = None
        if quote is not None:
            graph, recipe, elapsed, point, linear, constant = quote
            elapsed = finish_ordered(frame, elapsed, recipe.count, len(ids))
        if defer and (elapsed is None or (limit is not None and loop.now_s.ticks + elapsed >= limit.ticks)):
            # No scheduling was done for this step. Preserve its exact
            # quote (including any MoE draw) and issue it only once.
            flush()
            native = stable.issue(offered)
            resident, changes = native.num_scheduled_tokens, None
        if elapsed is None:
            result = rows.materialize(native, computed, rows.pages, resident, changes)
            break
        if observed:
            publish(graph, recipe, constant, 1, point, linear)
            graphs.execution._phase_wall_time_s["kernel_prediction"] += perf_counter() - started
        else:
            # Aggregate accounting only for identical programs and route sizes.
            key = id(graph), id(constant)
            record = pending.get(key)
            if record is None:
                record = pending[key] = [graph, recipe, constant, 0, 0, 0]
            record[3] += 1
            record[4] += point
            record[5] += linear
            prediction_wall += perf_counter() - started
        end = loop.now_s.ticks + elapsed
        if limit is not None and end >= limit.ticks:
            rows.boundary_plan = TimedPlan({}, (), None,
                dict(duration=Time.from_ticks(elapsed), ordered_path=True))
            result = rows.materialize(native, computed, rows.pages, resident, changes)
            break

        if defer:
            buffered += 1
            completed += 1
            for rid in ids:
                computed[rid] += 1
            loop.now_s = Time.from_ticks(end)
            frame.clear_finished()
            worker.audit_device()
            continue
        if observed:
            step = rows.materialize(native, computed, rows.pages, resident, changes)
            if step.kv_cache_events:
                worker._apply_kv(step, releasing=False)
            worker.peak = max(worker.peak, worker._kv_bytes)
            advance(1, elapsed)
            loop.now_s = Time.from_ticks(end)
            rows.complete(step)
            worker.steps.native_step(step)
            for item in progress:
                item["generated_tokens"] += 1
                item["last_token_s"] = loop.now_s
            stats["direct_table_steps"] += 1
            stats["private_group_steps"] += 1
        else:
            delta = 0
            for rid, history in computed.items():
                if rid not in resident:
                    delta += rows.update_pages(rid, rows.pages[rid], changes, None, None)
                c._computed_high_watermark[rid] = history + 1
            worker._kv_bytes += delta
            if not 0 <= worker._kv_bytes <= worker._kv_capacity:
                raise RuntimeError("KV event accounting exceeds the configured capacity")
            worker.peak = max(worker.peak, worker._kv_bytes)
            c._step_index += 1
            loop.now_s = Time.from_ticks(end)
            rows.feedback(native)
            frame.clear_finished()
            worker.audit_device()
            completed += 1
        if (sched.waiting or c._pending or c._deferred_requests or len(sched.running) != len(ids)
                or len(sched.requests) != len(ids) or loop.next_at is not None or worker._pause()):
            break
        for rid, req in zip(ids, sched.running):
            n = computed[rid] + 1
            if (req.request_id != rid or req.status.name != "RUNNING"
                    or req.num_computed_tokens != n or req.num_tokens != n + 1
                    or req.num_output_placeholders or req.spec_token_ids or c._prefix_replay_active[rid]):
                break
            computed[rid] = n
        else:
            continue
        break
    if buffered:
        flush()
    if pending:
        for record in pending.values():
            publish(*record)
        graphs.execution._phase_wall_time_s["kernel_prediction"] += prediction_wall
    if completed:
        advance(completed, loop.now_s.ticks - first)
        worker.tokens["decode"] += completed * len(ids)
        for item in progress:
            item["generated_tokens"] += completed
            item["last_token_s"] = loop.now_s
        stats["compact_decode_rows"] += completed * len(ids)
        stats["direct_table_steps"] += completed
        stats["private_group_steps"] += completed
    return result
