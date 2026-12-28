"""Supply already allocated KV slots to the pinned native scheduler.

Only stable synchronous length-only Decode rows can use this view. Each
native call to schedule still makes its own decision and receives its own
feedback. For this call only, unchanged groups return empty native slots.
The native allocator owns all transitions, including allocation, eviction,
recycling and preemption. Group indices stay in the original order.
"""


def compile_cache_charge(components):
    """Lower a windowed byte inventory once, without rounding each group.

    Each (rate, window) contributes rate * overlap([lo, hi), [0, window)).
    Rates are exact integers or Fractions. Group first, take a common
    denominator and round up only the final event, as in the source.
    This does not cache a request, a page placement or a hit decision.
    """
    from fractions import Fraction
    from math import lcm

    rates = {}
    for rate, cap in components:
        if type(rate) not in (int, Fraction) or (cap is not None and type(cap) is not int):
            return None
        rates[cap] = rates.get(cap, 0) + rate
    denominator = lcm(*(rate.denominator for rate in rates.values()))
    units = {cap: rate.numerator * (denominator // rate.denominator) for cap, rate in rates.items()}
    base = units.pop(None, 0)
    windows = tuple(sorted(units.items(), reverse=True))

    def charge(lo, hi):
        amount = base * (hi - lo)
        for cap, rate in windows:
            if cap <= lo:
                break
            amount += rate * (min(hi, cap) - lo)
        return -(-amount // denominator)

    return charge


def _leading_holes(ids, null):
    if not ids or ids[0] != null:
        return 0
    # Check the whole suffix. A hole in it implies a real ID before it.
    holes = ids.count(null)
    return holes if null not in ids[holes:] else 0


def changed_runs(target, previous, null):
    """Runs of physical IDs not retained by an earlier verified snapshot.

    Snapshot validation guarantees unique real IDs in each group. Appending
    to an unchanged prefix cannot reintroduce any of its real IDs. A window
    that only discarded its leading pages needs no set or per-index scan
    when reporting its terminal release. Arbitrary holes and recycled IDs
    still use the exact set difference in the original physical order.
    """
    end = len(target)
    if not end:
        return ()
    shared = min(end, len(previous))
    if target[:shared] == previous[:shared]:
        if end == shared:
            return ()
        holes = target[shared:].count(null)
        if not holes:
            return ((shared, end),)
        first = shared + holes
        if first == end:
            return ()
        if null not in target[first:]:
            return ((first, end),)
    offset = _leading_holes(target, null)
    keep = set(previous[_leading_holes(previous, null):])
    runs = []
    start = None
    for i, block in enumerate(target[offset:], offset):
        if block != null and block not in keep:
            if start is None:
                start = i
        elif start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, end))
    return runs


def _bind_empty_drains(view, group_type):
    """Skip only empty bookkeeping in synchronous, no-prefix page groups.

    The pinned Full/Sliding managers have empty new-step hooks and maintain
    separate pending lists. The public scheduler sees fresh containers on
    every call. A queued copy, offload or zeroing request always goes to
    the original manager in full, including copies that retain an endpoint.
    """
    manager = view.native
    coord = manager.coordinator
    groups = coord.single_type_managers

    def standard(name, method, field=None):
        original = getattr(group_type, method, None)
        if not callable(original) or name in vars(manager) or not hasattr(manager, name):
            return False
        return all(getattr(getattr(group, method, None), "__func__", None) is original
                   and (field is None or type(getattr(group, field, None)) is list)
                   for group in groups)

    if ("new_step_starts" not in getattr(coord, "__dict__", {})
            and standard("new_step_starts", "new_step_starts")):
        view.new_step_starts = lambda: None
    if standard("take_boundary_state_offloads", "take_pending_boundary_state_offloads",
                "_pending_boundary_state_offloads"):
        def offloads():
            for group in groups:
                if group._pending_boundary_state_offloads:
                    return manager.take_boundary_state_offloads()
            return {}
        view.take_boundary_state_offloads = offloads
    if standard("take_kv_cache_block_copies", "take_pending_cow_copies", "_pending_cow_copies"):
        def copies():
            for group in groups:
                if group._pending_cow_copies:
                    return manager.take_kv_cache_block_copies()
            return [], []
        view.take_kv_cache_block_copies = copies
    if standard("take_new_block_ids", "take_new_block_ids", "new_block_ids"):
        def zeroing():
            for group in groups:
                if group.new_block_ids:
                    return manager.take_new_block_ids()
            return []
        view.take_new_block_ids = zeroing
    view.plain_hooks = all(name in vars(view) and getattr(view, name) != getattr(manager, name)
                           for name in ("new_step_starts", "take_boundary_state_offloads",
                                        "take_kv_cache_block_copies", "take_new_block_ids"))


class ReservedSlots:
    def __init__(self, manager, geometry):
        self.native = manager
        self.geometry = geometry
        self.empty = manager.empty_kv_cache_blocks
        self.request = None
        self.batch = None
        self.resident = set()
        self.used = False
        self.due = 0
        self.deadline = -1
        self.views = {}
        self.single_deadline = False
        self.all_groups = (1 << len(geometry)) - 1
        self.subsets = 0
        self.changed = None
        self.changes = {}
        self.other = -1
        # Start with the native bookkeeping methods. Only the pinned
        # synchronous groups can specialize an empty queue below.
        for name in ("new_step_starts", "get_num_common_prefix_blocks",
                     "take_boundary_state_offloads", "take_kv_cache_block_copies",
                     "take_new_block_ids", "take_events"):
            if hasattr(manager, name):
                setattr(self, name, getattr(manager, name))

    @classmethod
    def create(cls, scheduler, sliding):
        from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinatorNoPrefixCache
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        from vllm.v1.core.sched.scheduler import Scheduler
        manager = scheduler.kv_cache_manager
        if (type(scheduler) is not Scheduler or type(manager) is not KVCacheManager
                or type(manager.coordinator) is not KVCacheCoordinatorNoPrefixCache
                or manager.enable_caching or scheduler.num_lookahead_tokens or scheduler.connector is not None
                or "allocate_slots" in vars(manager) or not sliding
                or any(manager.empty_kv_cache_blocks.blocks)):
            return None
        geometry = []
        # DecodeRows has already required exact FullAttentionManager and
        # SlidingWindowManager types. Use the physical group width, which
        # can differ from the scheduler's common alignment.
        for group, slide in zip(manager.coordinator.single_type_managers, sliding, strict=True):
            width = group.block_size
            if (group.enable_caching or type(width) is not int or width <= 1
                    or not hasattr(group, "_partial_hit_reqs")):
                return None
            retained = None
            if slide:
                retained = group.sliding_window - 1 + group.extra_retained_tokens
                if type(retained) is not int or retained < 0:
                    return None
            geometry.append((width, retained, group._partial_hit_reqs))
        view = cls(manager, tuple(geometry))
        # Only the pinned full/sliding managers used by DecodeRows have
        # this one-token reservation contract. Preserve any customized
        # demand or release hooks, even on instances of the pinned classes.
        view.single_deadline = all(
            not {"get_num_blocks_to_allocate", "remove_skipped_blocks",
                 "allocate_new_blocks"}.intersection(vars(group))
            for group in manager.coordinator.single_type_managers)
        from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
        _bind_empty_drains(view, SingleTypeKVCacheManager)
        return view

    def __getattr__(self, name):
        return getattr(self.native, name)

    def end(self, rid, windows, maximum):
        """Exclusive computed length of the first possible native change.

        Appending at h needs ceil((h+1)/width) slots. A window may null
        floor(max(0,h-retained)/width) leading slots. The current contiguous
        prefix is already null, so the *next* release needs first+1.
        """
        limit = other = maximum
        due, bit = 0, 1
        self.deadline = -1
        for (page, mapping), (width, retained, partial) in zip(windows, self.geometry, strict=True):
            if rid in partial or mapping.get(rid) is not page.live:
                return -1
            capacity = len(page.live) * width
            if retained is not None:
                release = (page.first + 1) * width + retained
                if release < capacity:
                    capacity = release
            if capacity < limit:
                other, limit, due = limit, capacity, bit
            elif capacity == limit:
                due |= bit
            elif capacity < other:
                other = capacity
            bit <<= 1
        self.deadline, self.due, self.other = limit, due, other
        return limit

    def _deadline(self, rid, index, page, mapping):
        width, retained, partial = self.geometry[index]
        if rid in partial or mapping.get(rid) is not page.live:
            return -1
        capacity = len(page.live) * width
        if retained is not None:
            capacity = min(capacity, (page.first + 1) * width + retained)
        return capacity

    def renew(self, rid, windows, maximum):
        """Recheck the only modified group until a different group is due.

        Called inside one synchronous scheduler continuation. A full
        rescan is required after an ambiguous change, after simultaneous
        deadlines or on entering another grant. The second threshold is
        exclusive, so a tie always re-evaluates both groups.
        """
        if self.changed is not None and len(self.changed) == 1:
            index = self.changed[0]
            capacity = self._deadline(rid, index, *windows[index])
            if capacity < self.other:
                self.deadline = capacity
                return capacity
        return self.end(rid, windows, maximum)

    def _project(self, mask):
        """Keep the native manager, block pool and allocation order per group.

        The pinned no-prefix coordinator loops over single_type_managers
        in order. An unchanged group has zero demand, an empty return
        and no side effects. Give the native implementation only the
        groups due at this tick, then restore the original group indices.
        No KV page, free list, prefix or mutable token state is copied.
        """
        if len(self.views) >= 32:
            return None
        groups = self.native.coordinator.single_type_managers
        indices = tuple(i for i in range(len(groups)) if mask & (1 << i))
        # Do not copy a native manager or its coordinator. Each operation
        # below is on the same group, pool and queue that the scheduler owns.
        selected = tuple((i, groups[i], self.empty.blocks[i]) for i in indices)
        self.views[mask] = result = indices, selected
        return result

    def _allocate_due(self, request, num_new_tokens, kwargs):
        view = self.views.get(self.due) or self._project(self.due)
        if not view or self.expected >= self.native.max_model_len:
            return self.native.allocate_slots(request, num_new_tokens, **kwargs)
        indices, selected = view
        rid, history = request.request_id, self.expected
        total = history + 1
        # Pinned synchronous no-prefix path. All applicable releases precede
        # *any* demand query. Insufficient space returns None to the native
        # scheduler for preemption, without allocating a partial result.
        needed = None
        if self.single_deadline:
            # With one additional token, a group can require at most one
            # block. A release replaces an existing slot by a null block,
            # preserving list length. Verify all groups before releasing
            # anything so that the general demand query remains available.
            demand = 0
            for index, group, _ in selected:
                width, _, partial = self.geometry[index]
                live = group.req_to_blocks.get(rid)
                if live is None or rid in partial:
                    break
                capacity = len(live) * width
                if history > capacity:
                    break
                demand += history == capacity
            else:
                needed = demand
                for index, group, _ in selected:
                    width, retained, _ = self.geometry[index]
                    if (retained is not None and history >= retained + width
                            and (history - retained) % width == 0):
                        group.remove_skipped_blocks(rid, history, request.num_prompt_tokens)
        if needed is None:
            for _, group, _ in selected:
                group.remove_skipped_blocks(rid, history, request.num_prompt_tokens)
            needed = 0
            for _, group, empty in selected:
                needed += group.get_num_blocks_to_allocate(rid, total, empty, history, history, total)
        if needed and needed > self.native.block_pool.get_num_free_blocks():
            return None
        self.subsets += 1
        self.changed = indices
        if self.batch is not None:
            self.changes[rid] = indices
        if not needed:
            # The capacity check follows the release. With no
            # prefix hits or CoW, a release-only transition returns empty.
            return self.empty
        full = [[] for _ in self.geometry]
        for index, group, _ in selected:
            full[index] = group.allocate_new_blocks(rid, total, total)
        return self.native.create_kv_cache_blocks(tuple(full))

    def issue(self, scheduler, schedule, request, history):
        self.changed = None
        self.expected = history
        self.request, self.used = request, False
        if scheduler.kv_cache_manager is not self.native:
            self.request = None
            return schedule()
        scheduler.kv_cache_manager = self
        try:
            return schedule()
        finally:
            scheduler.kv_cache_manager = self.native
            self.request = None

    def issue_batch(self, scheduler, computed, pages, maps, deadlines=None):
        """Certify each running request independently, once per schedule.

        A retry after preemption cannot use its previous reservation. Any
        empty or changed native decision is normalized by DecodeRows using
        the original snapshot before changes to the page mirrors.
        """
        self.resident.clear()
        if scheduler.kv_cache_manager is not self.native:
            self.changes.clear()
            if deadlines is not None:
                deadlines.clear()
            return scheduler.schedule()
        batch = {}
        ceiling = self.native.max_model_len if deadlines is not None else None
        for rid, history in computed.items():
            saved = deadlines.get(rid) if deadlines is not None else None
            if saved is not None and history <= saved[0]:
                limit, mask, other = saved
            else:
                # Page changes of the previous issue have been applied to
                # these mirrors. Only a single unambiguous change can keep
                # the untouched groups' deadline. A tie always rescans.
                limit = -1
                updated = self.changes.get(rid) if saved is not None else None
                if updated and len(updated) == 1 and history == saved[0] + 1:
                    index = updated[0]
                    _, mask, other = saved
                    if mask == 1 << index:
                        end = self._deadline(rid, index, pages[rid][index], maps[index])
                        if history <= end < other:
                            limit = end
                if limit < 0:
                    limit = self.end(rid, zip(pages[rid], maps, strict=True),
                                     ceiling if ceiling is not None else history + 1)
                    mask, other = self.due, self.other
                if deadlines is not None:
                    deadlines[rid] = limit, mask, other
            if history < limit or (history == limit and mask and mask != self.all_groups):
                batch[rid] = scheduler.requests[rid], history, limit, mask
            elif deadlines is not None:
                deadlines.pop(rid, None)
        self.changes.clear()
        if not batch:
            return scheduler.schedule()
        self.batch = batch
        scheduler.kv_cache_manager = self
        try:
            return scheduler.schedule()
        finally:
            scheduler.kv_cache_manager = self.native
            self.batch = self.request = None
            # A retry, delegated call or divergent decision cannot extend a
            # no-op promise. Only a native subset issue may renew a
            # changed group on the next loop iteration.
            if deadlines and len(self.resident) + len(self.changes) != len(computed):
                for rid in computed:
                    if rid not in self.resident and rid not in self.changes:
                        deadlines.pop(rid, None)

    def allocate_slots(self, request, num_new_tokens, *args, **kwargs):
        if self.batch is not None:
            reservation = self.batch.pop(request.request_id, None)
            self.request = None
            self.used = False
            if reservation is not None:
                self.request, self.expected, self.deadline, self.due = reservation
            else:
                self.resident.discard(request.request_id)
                self.changes.pop(request.request_id, None)
        if (request is self.request and not self.used and type(num_new_tokens) is int
                and num_new_tokens == 1 and not args
                and (not kwargs or (len(kwargs) == 1 and kwargs.get("num_lookahead_tokens") == 0))
                and request.num_computed_tokens == self.expected and not request.num_in_flight_tokens
                and request.status.name == "RUNNING"):
            if self.expected == self.deadline:
                self.request = None
                return self._allocate_due(request, num_new_tokens, kwargs)
            self.used = True
            if self.batch is not None:
                self.resident.add(request.request_id)
            return self.empty
        self.request = None
        self.used = False
        self.changed = None
        return self.native.allocate_slots(request, num_new_tokens, *args, **kwargs)
