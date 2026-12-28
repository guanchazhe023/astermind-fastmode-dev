"""W41 stable Decode dispatch. AdmissionFence is owned by the V1 engine."""

from types import SimpleNamespace

from astermind.engine.clock import Time


def install(sim, sm, cid, b, counts, pack):
    c = sim.cells[cid]
    ex = sim.executors[cid]
    assert (
        not sim.host.controller
        and not sim.config.migrations
        and not sim.executor.boundary_listeners
    )
    assert c._native_fast_plan and c._fast_pair and not ex.link_contention
    assert c._count_output_only is sim and ex.predictor.name == "glm-5.3"
    plane = c._fast_pair[0]
    multi = b.dp > 1
    replicas = list(plane.replicas) if multi else [c.backend]
    lanes = []
    for j, rep in enumerate(replicas):
        ctl = rep._control_plane._connection.control
        s = ctl.scheduler
        (g,) = s.kv_cache_manager.coordinator.single_type_managers
        assert g.block_size == s.hash_block_size == 64 and not s.num_lookahead_tokens
        assert not s.connector and not s.ec_connector and not s.defer_block_free
        assert not s.enable_return_routed_experts and not s.dynamic_sd_lookup
        assert ctl._fast_steps_enabled and ctl._omit_record_history
        lanes.append((j, ctl, s, g))
        for name in ("complete_step", "has_work"):
            setattr(rep, name, getattr(ctl, name))

        def plan(now, ctl=ctl):
            if not ctl.has_work() and ctl.pending is None:
                counts["idle_plan_skipped"] += 1
                return None
            return ctl.plan_step(now)

        rep.plan_step = plan
    if not multi:
        c.backend.add_request = ctl.add_request
        c.storage_rpc = lambda action, *args: getattr(ctl, action)(*args)
    else:
        # Keep the coordinator's session ownership and aggregation. Only
        # replace the local transport for an in-process StorageControlPlane.
        for rep, (_, owner, _, _) in zip(replicas, lanes, strict=True):
            rep._control_plane.rpc = lambda action, *args, owner=owner: getattr(
                owner, action
            )(*args)
    c._fast_pair = None
    fallback = c._dispatch
    fence = sim._admission_fence
    pages = slots = True

    def dispatch(*, continuing=False):
        if (
            not continuing
            or c._inflight
            or c._closed
            or c._dispatch_pending
            or c._waiting
            or c._migration_pause is not None
            or (multi and plane._pending is not None)
        ):
            return fallback(continuing=continuing)
        limit = 62 if pack else 1
        edges = []
        busy = []
        refs = []
        sizes = [0] * b.dp
        for j, ctl, s, g in lanes:
            if ctl.scheduler is not s or ctl.pending is not None:
                return fallback(continuing=True)
            if not s.requests:
                continue
            running = s.running
            if (
                not running
                or s.waiting
                or getattr(s, "skipped_waiting", None)
                or s.finished_req_ids
                or len(running) != len(s.requests)
                or len(running) > min(64, s.max_num_scheduled_tokens)
                or s.prev_step_scheduled_req_ids != s.requests.keys()
            ):
                return fallback(continuing=True)
            busy.append(ctl)
            sizes[j] = len(running)
            boundary = False
            for r in running:
                uid = r.request_id
                h = r.num_computed_tokens
                offset = h % 64
                if (
                    not pages
                    and offset in (0, 62, 63)
                    or not r.num_output_tokens
                    or r.num_tokens != h + 1
                    or ctl.highwater[uid] > h
                    or r.num_in_flight_tokens
                    or r.num_output_placeholders
                    or r.spec_token_ids
                    or r.is_prefill_chunk
                    or len(g.req_to_blocks[uid]) != (h + 63) // 64
                    or g.req_to_blocks[uid][-1].is_null
                    or g.num_cached_block.get(uid, 0) != h // 64
                    or ctl._published.get(uid, 0) != h // 64
                ):
                    return fallback(continuing=True)
                if offset in (0, 63):
                    limit = min(limit, 1)
                    boundary = True
                else:
                    limit = min(limit, (63 if pages else 62) - offset)
                limit = min(
                    limit,
                    ctl.specs[uid].output_tokens - r.num_output_tokens - 1,
                    s.max_model_len - h - 2,
                )
                if limit < 1:
                    return fallback(continuing=True)
                refs.append((ctl, r, uid, h, j))
            if boundary:
                if ctl.pool.get_num_free_blocks() < len(running):
                    return fallback(continuing=True)
                edges.append(ctl)
        if limit < 1 or not refs:
            return fallback(continuing=True)
        start = sim.loop.now_s
        native = {}
        publish = []
        if edges and slots:
            # Same FullAttention allocation calls as Scheduler.schedule. No
            # waiting, preemption, lookahead, deferred frees, or offload here.
            assert limit == 1
            for lane in edges:
                mgr = lane.scheduler.kv_cache_manager
                mgr.new_step_starts()
                (g,) = mgr.coordinator.single_type_managers
                for req in lane.scheduler.running:
                    h = req.num_computed_tokens
                    if h % 64 not in (0, 63):
                        continue
                    blocks = mgr.allocate_slots(req, 1)
                    assert blocks is not None
                    uid = req.request_id
                    assert len(g.req_to_blocks[uid]) == h // 64 + 1
                    if h % 64 == 63:
                        block = g.req_to_blocks[uid][-1]
                        assert (
                            block.block_hash is not None
                            and g.num_cached_block[uid] == (h + 1) // 64
                        )
                        publish.append((lane, uid, block, (h + 1) // 64))
            c._record_load()
        elif edges:
            # Preserve the real allocator, hash publication and preemption
            # checks on every page transition. Never merge across a transition.
            for lane in edges:
                ids = [r.request_id for r in lane.scheduler.running]
                plan = lane.plan_step(start)
                assert (
                    not plan.finished_request_ids
                    and not plan.schedule.preempted_request_ids
                )
                assert list(plan.generated_tokens) == ids and all(
                    x == 1 for x in plan.generated_tokens.values()
                )
                assert all(
                    x.phase == "decode" and x.scheduled_tokens == 1
                    for x in plan.schedule.requests
                )
                native[lane] = plan
            c._record_load()
        tick = start.ticks
        # Only the start of the final ordinary step can precede a new
        # arrival. Its completion stays in the global queue, as in W41.
        k, tick = b.chain(sizes, refs, limit, tick, fence, cid)
        end = Time.from_ticks(tick)
        dur = end - start
        view = [
            SimpleNamespace(request_id=u, computed_tokens=h, phase="decode")
            for _, _, u, h, _ in refs
        ]
        c._inflight = SimpleNamespace(schedule=SimpleNamespace(requests=view)), start

        def done():
            assert sim.loop.now_s == end
            for lane, plan in native.items():
                lane.complete_step(plan, end)
            for lane, uid, block, cursor in publish:
                assert lane._published.get(uid, 0) == cursor - 1
                lane.ready_hashes[block.block_id] = block.block_hash
                lane._published[uid] = cursor
            for ctl, r, uid, h, j in refs:
                assert ctl.scheduler.requests[uid] is r
                if ctl not in native:
                    assert r.num_computed_tokens == h
                    ctl.highwater[uid] = r.num_computed_tokens = h + k
                    r.append_output_token_ids([0] * k)
                assert r.num_computed_tokens == h + k and r.num_tokens == h + k + 1
                p = c._progress[uid]
                p["generated_tokens"] += k
                p["last_token_s"] = end
                p["decode_active_s"] += dur
            for ctl in busy:
                if ctl in native:
                    continue
                ctl.index += k
                ctl.version += 2 * k
            if multi:
                plane._step_index += k
            c._inflight = None
            c.steps.count += k
            sm.counts["batches"] += k
            sm.tokens["decode"] += k * len(refs)
            sim.outputs.count += k * len(refs)
            counts["page_steps" if edges else "interior"] += k
            counts["spans"] += 1
            counts["idle_interior"] += k * (b.dp - len(busy))
            if ex._on_batch_boundary:
                ex._on_batch_boundary()
            c._continue_batch()

        sim.loop.schedule(end, 1, "cell:fast-mode-complete", done, owner_id=cid)

    c._dispatch = dispatch
