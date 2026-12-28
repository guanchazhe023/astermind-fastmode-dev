"""Uniform prefix admission and physical observation of vLLM cache groups."""

from collections import defaultdict
from copy import copy
from operator import is_
from types import FunctionType, MemberDescriptorType, MethodType

from astermind.engine.compute.sysprism.src.serving._reuse import _BYPASS_REUSE
from astermind.engine.compute.sysprism.src.serving.workload.source_checks_native import source_checks
from astermind.engine.compute.sysprism.src.serving.kv_cache.kv_cache_events import KVCacheAction, KVCacheEvent


def first_query_tokens(scheduler, native, computed_tokens):
    """Maximum WAITING query for a declared prefix, including 0.30 padding."""
    remaining = native.num_tokens - computed_tokens
    if (remaining == 1 and computed_tokens > 0 and scheduler.num_spec_tokens
            and scheduler.dynamic_sd_lookup is None and scheduler.num_sampled_tokens_per_step > 0
            and native.num_tokens + scheduler.num_spec_tokens
                + scheduler.num_sampled_tokens_per_step <= scheduler.max_model_len):
        return remaining + scheduler.num_spec_tokens
    return remaining


def pd_completed_prefix(scheduler, native, pending):
    """Do not expose unfinished D writes to a concurrent handoff.

    allocate_slots can hash a complete page at schedule time, including a
    decode token that completes a later request's real prompt prefix.
    A later row of that batch can share them, but an independent PD lookup
    may arrive before the runner produces the data. Restrict its hash chain
    at the first such physical page. The native lookup still applies its
    own speculative tail rule. Other aliases and the Host lookup are intact.
    """
    manager = scheduler.kv_cache_manager
    unit = scheduler.block_size
    limit = len(native.block_hashes)
    for step, _ in pending:
        for row in step.schedule.requests:
            first = row.computed_tokens // unit
            stop = min(limit, (row.computed_tokens + row.scheduled_tokens) // unit)
            if first >= stop:
                continue
            # The live request may already have been released by the
            # preceding async output. Prefer the exact scheduled IDs.
            if row.kv_block_ids:
                page_ids, = row.kv_block_ids
            else:
                page_ids, = manager.get_blocks(row.request_id).get_block_ids()
            for index in range(first, stop):
                match = manager.block_pool.get_cached_block(native.block_hashes[index], (0,))
                if match and match[0].block_id == page_ids[index]:
                    limit = index
                    break
    if limit < len(native.block_hashes):
        native = copy(native)
        native.block_hashes = native.block_hashes[:limit]
    # 0.30 additionally reports cached recomputations. Only the blocks
    # and the hit length belong to the handoff.
    return manager.get_computed_blocks(native)[:2]


def pd_recovery_headroom(scheduler, reservations, native_reserved):
    """Keep a recovery path open while later D arrivals cannot be preempted.

    A handed-off request owns its receive pages before it can run. If the
    FCFS head is preempted, 0.30 must re-admit that head *before* a younger
    WAITING receiver can enter RUNNING and become preemptible. Preserve
    enough free pages for one such replay, using the submitted max_tokens
    bound (the final sample needs no KV) and native lookahead. This is a
    capacity check at handoff, not a physical allocation or a batch limit.
    """
    manager = scheduler.kv_cache_manager
    unit = scheduler.block_size
    needed = native_reserved
    incoming = (native for native, _ in reservations.values())
    for native in (*scheduler.requests.values(), *incoming):
        if native.is_finished():
            continue
        blocks, = manager.get_blocks(native.request_id).blocks
        extent = min(scheduler.max_model_len, native.num_prompt_tokens + native.max_tokens - 1
                     + scheduler.num_lookahead_tokens)
        needed = max(needed, (extent + unit - 1) // unit - len(blocks))
    return needed


class ScopedPrefixAdmission:
    """Protect async readers and seed private pages just before native lookup.

    The scheduler still looks up, allocates, reads and stores these blocks.
    Temporary references prevent eviction between a failed allocation and its
    retry. Only the initial placement is external to the native cache policy.
    """

    def __init__(self, scheduler, requests, geometry, cpu_owners, observer, *,
                 effective_hits=None, destination=False):
        if not destination and effective_hits is None:
            raise ValueError("native prefix admission requires scheduler-resolved hit lengths")
        self.observer = observer
        self.scheduler = scheduler
        self.requests = requests
        self.cpu_owners = cpu_owners
        self.block_tokens, self.page_bytes = geometry
        self.gpu = scheduler.kv_cache_manager.block_pool
        self.cpu = (scheduler.connector.scheduler_manager.cpu_block_pool
                    if scheduler.connector is not None else None)
        self.placed = set()
        self.waiting = set()
        self.pins = {}
        self.capacity_events = []
        self.allocate = scheduler.kv_cache_manager.allocate_slots
        scheduler.kv_cache_manager.allocate_slots = self._allocate
        if destination:
            # A D request gets no external fixed placement, even on resume.
            return
        self.effective_hits = effective_hits
        self.lookup = scheduler._get_local_prefix_cache_hit
        scheduler._get_local_prefix_cache_hit = self._lookup
        # A declared usable hit already includes valid draft state for this
        # request's exact continuation. Dynamic lookups (including resume)
        # still use the installed coordinator's conservative MTP tail drop.
        self.gpu_lookup = copy(scheduler.kv_cache_manager.coordinator)
        self.gpu_lookup.eagle_group_ids = set()
        if self.cpu is not None:
            self.connector = scheduler.connector.scheduler_manager
            self.cpu_lookup = copy(self.connector.cpu_coordinator)
            self.cpu_lookup.eagle_group_ids = set()
            self.matched = self.connector.get_num_new_matched_tokens
            self.connector.get_num_new_matched_tokens = self._matched

    def _matched(self, native, local_tokens):
        if native.request_id not in self.pins:
            return self.matched(native, local_tokens)
        original = self.connector.cpu_coordinator
        self.connector.cpu_coordinator = self.cpu_lookup
        try:
            return self.matched(native, local_tokens)
        finally:
            self.connector.cpu_coordinator = original

    def _local_hit(self, native):
        blocks, tokens, _ = self.gpu_lookup.find_longest_cache_hit(
            native.block_hashes, native.num_tokens - 1)
        return self.scheduler.kv_cache_manager.create_kv_cache_blocks(blocks), tokens, 0, False

    def _placement_pages(self, native, full, hbm):
        """Count native admission pages before deducting live local hits.

        A failed native allocation must not leave an unscheduled private
        prefix pinned ahead of a preempted request. Match allocate_slots'
        full-sequence and watermark checks. An async load only allocates
        the prefix, leaving the in-flight prefill reservation untouched.
        """
        if not full:
            return 0
        scheduler = self.scheduler
        watermark = scheduler.kv_cache_manager.watermark_blocks if scheduler.running else 0
        prompt = scheduler._request_remaining_blocks(native) if scheduler.scheduler_reserve_full_isl else 0
        if full > hbm:
            needed = full + scheduler._inflight_prefill_reserved_blocks()
        else:
            prefix = full * self.block_tokens
            query = first_query_tokens(scheduler, native, prefix)
            extent = min(prefix + query + scheduler.num_lookahead_tokens, scheduler.max_model_len)
            needed = (extent + self.block_tokens - 1) // self.block_tokens
        return max(prompt, needed) + watermark

    def _would_strand_reader(self, native, pages, fresh):
        """Leave room for a non-preemptible reader's first model iteration.

        0.30 reserves the remaining *input* for in-flight prefills. With
        speculation the next allocate_slots also needs lookahead. Deny an
        additional async load only if its pins would make the earlier read
        impossible even after all unrelated pages were released. No pages
        are fabricated, preallocated or removed from the native free list.
        """
        scheduler = self.scheduler
        if not scheduler.num_lookahead_tokens or not scheduler._inflight_prefills:
            return False
        unit = self.block_tokens
        usable = self.gpu.num_gpu_blocks - 1
        pinned = {page.block_id for page in pages}
        remaining = 0
        for reader in scheduler._inflight_prefills:
            if reader.status.name == "RUNNING":
                continue
            blocks, = scheduler.kv_cache_manager.get_blocks(reader.request_id).blocks
            pinned.update(b.block_id for b in blocks)
            start = reader.num_computed_tokens
            query = min(first_query_tokens(scheduler, reader, start), scheduler.max_num_scheduled_tokens)
            extent = min(start + query + scheduler.num_lookahead_tokens, scheduler.max_model_len)
            remaining = max(remaining, (extent + unit - 1) // unit - len(blocks))
        occupied = len(pinned) + fresh
        reserved = scheduler._inflight_prefill_reserved_blocks()
        if occupied + reserved > usable or occupied + remaining <= usable:
            return False  # Native reservations already suffice.
        # Leave ordinary capacity denials (including DMA-pinned pages)
        # to allocate_slots. Only evictable local hits leave the free list
        # on touch, so already shared pages cost no additional free slots.
        free = self.gpu.get_num_free_blocks()
        required = self._placement_pages(native, len(pages) + fresh, len(pages))
        required -= sum(page.ref_cnt > 0 for page in pages)
        if required > free:
            return False
        if self.observer is not None and self.observer.recording:
            self.observer.blocked.append(dict(request_id=native.request_id, reason="mtp_load_headroom",
                hbm_free=free, native_required=required, projected_pinned=occupied,
                usable=usable, native_reserved=reserved, first_iteration_required=remaining))
        return True

    def _lookup(self, native):
        request_id = native.request_id
        request = self.requests[request_id]
        if request_id in self.pins:
            return self._local_hit(native)
        if request.private_prefix is None or request_id in self.placed:
            return self.lookup(native)
        unit = self.block_tokens
        prefix = request.private_prefix
        full = self.effective_hits[request_id] // unit
        hbm, remainder = divmod(prefix.hbm_tokens, unit)
        if remainder or hbm > full or self.scheduler.hash_block_size != unit:
            raise ValueError("private prefix must match the native cache and hash block size")
        first_host = 0 if prefix.initial_host_backup else hbm
        host = full - first_host
        if host and (self.cpu is None or host >= self.cpu.num_gpu_blocks):
            usable = self.cpu.num_gpu_blocks - 1 if self.cpu else 0
            raise ValueError(f"private prefix for {request_id!r} exceeds usable Host capacity: "
                             f"requires {host} pages, available {usable}")
        if full >= self.gpu.num_gpu_blocks:
            raise ValueError(f"private prefix for {request_id!r} exceeds usable HBM capacity: "
                             f"requires {full} pages, available {self.gpu.num_gpu_blocks - 1}")
        required = self._placement_pages(native, full, hbm)
        if (required > self.gpu.get_num_free_blocks()
                or host and host > self.cpu.get_num_free_blocks()):
            # No partial installation. Stop this request at the native
            # allocation boundary and retry after capacity is released.
            self.waiting.add(request_id)
            if self.observer is not None and self.observer.recording:
                self.observer.blocked.append(dict(request_id=request_id,
                    reason="private_placement", hbm_required=required, host_required=host,
                    hbm_free=self.gpu.get_num_free_blocks(),
                    host_free=self.cpu.get_num_free_blocks() if self.cpu else 0))
            return self.lookup(native)
        self.waiting.discard(request_id)
        if full > hbm and self._would_strand_reader(native, (), full):
            self.waiting.add(request_id)
            return self.lookup(native)
        from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

        hashes = [make_block_hash_with_group_id(key, 0)
                  for key in native.block_hashes[:full]]
        if len(hashes) != full:
            raise RuntimeError("native hash chain cannot cover the declared prefix")
        gpu_pages = self.gpu.get_new_blocks(hbm) if hbm else []
        cpu_pages = self.cpu.get_new_blocks(host) if host else []
        for page, key in zip(gpu_pages, hashes[:hbm], strict=True):
            self.gpu._insert_block_hash(key, page, num_tokens=unit)
        for index, page in enumerate(cpu_pages, first_host):
            if page.block_id in self.cpu_owners:
                old_id, start, _ = self.cpu_owners.pop(page.block_id)
                self.capacity_events.append(KVCacheEvent(old_id, KVCacheAction.RELEASE,
                    "host", start, start + unit, self.page_bytes))
            self.cpu._insert_block_hash(hashes[index], page, num_tokens=unit)
            self.cpu_owners[page.block_id] = request_id, index * unit, 0
        if host:
            self.capacity_events.append(KVCacheEvent(request_id, KVCacheAction.ALLOCATE,
                "host", first_host * unit, full * unit, host * self.page_bytes))
        if self.observer is not None:
            if self.observer.recording:
                self.observer.placements.append(dict(request_id=request_id,
                    hbm=[p.block_id for p in gpu_pages], host=[p.block_id for p in cpu_pages],
                    host_token_start=first_host * unit))
            self.observer.remember(request_id, ([p.block_id for p in gpu_pages],))
        self.pins[request_id] = gpu_pages, cpu_pages
        self.placed.add(request_id)
        result = self._local_hit(native)
        if result[1] != hbm * unit:
            raise RuntimeError(f"native HBM lookup returned {result[1]} of {hbm * unit} declared tokens")
        return result

    def _allocate(self, request, num_new_tokens, *args, **kwargs):
        request_id = request.request_id
        if request_id in self.waiting:
            return None
        if (num_new_tokens == 0 and request_id not in self.pins
                and kwargs["delay_cache_blocks"] and kwargs["num_external_computed_tokens"]):
            local, = kwargs["new_computed_blocks"].blocks
            reads, tail = divmod(kwargs["num_external_computed_tokens"], self.block_tokens)
            if tail:
                raise ValueError("SimpleCPU reads require complete physical pages")
            if self._would_strand_reader(request, local, reads):
                return None
        blocks = self.allocate(request, num_new_tokens, *args, **kwargs)
        if blocks is not None and request_id in self.pins:
            gpu_pages, cpu_pages = self.pins.pop(request_id)
            if gpu_pages:
                self.gpu.free_blocks(gpu_pages)
            if cpu_pages:
                self.cpu.free_blocks(cpu_pages)
        return blocks

    def take_events(self):
        events = self.capacity_events
        self.capacity_events = []
        return events


class DraftKVValidity:
    """Track draft holes from target-only imports and the draft length guard.

    The target and drafter share page IDs. Inside the committed target
    prefix, imported or skipped rows can lack draft writes. Record those
    spans per physical page so reuse, preemption and DMA preserve them.
    Lookahead outside the committed prefix is never consumed as history.
    """

    def __init__(self, block_tokens):
        self.unit = block_tokens
        self.missing = {"hbm": {}, "host": {}}

    def recycle(self, tier, page):
        if page in self.missing[tier]:
            del self.missing[tier][page]

    def skip(self, pages, start, end):
        if not 0 <= start <= end <= len(pages) * self.unit:
            raise RuntimeError("skipped draft rows exceed allocated target pages")
        gaps = self.missing["hbm"]
        while start < end:
            index, offset = divmod(start, self.unit)
            size = min(end - start, self.unit - offset)
            page = pages[index]
            if page not in gaps:
                gaps[page] = []
            ranges = gaps[page]
            if ranges and ranges[-1][1] == offset:
                ranges[-1] = (ranges[-1][0], offset + size)
            elif ranges and ranges[-1][1] > offset:
                raise RuntimeError("skipped draft writes overlap committed cache positions")
            else:
                ranges.append((offset, offset + size))
            start += size

    def copy(self, pairs, *, load):
        hbm, host = self.missing["hbm"], self.missing["host"]
        for gpu, cpu in pairs:
            src, dst, before, after = (hbm, host, gpu, cpu) if not load else (host, hbm, cpu, gpu)
            if after in dst:
                raise RuntimeError("draft DMA destination was not freshly allocated")
            if before in src:
                dst[after] = list(src[before])

    def intervals(self, pages, start, end):
        if not 0 <= start <= end <= len(pages) * self.unit:
            raise RuntimeError("draft history exceeds pinned target pages")
        gaps = self.missing["hbm"]
        if not gaps:
            return ()
        result = []
        for index in range(start // self.unit, -(-end // self.unit)):
            page = pages[index]
            if page not in gaps:
                continue
            base = index * self.unit
            for low, high in gaps[page]:
                left, right = max(start, base + low), min(end, base + high)
                if left < right:
                    if result and result[-1][1] == left:
                        result[-1] = result[-1][0], right
                    else:
                        result.append((left, right))
        return tuple(result)

    def context_start(self, pages, computed):
        gaps = self.intervals(pages, 0, computed)
        return gaps[-1][1] if gaps else 0


class _ReclaimablePages:
    """Observe one vLLM 0.30 pool's free, hashed physical pages."""

    def __init__(self, pool):
        self.pool = pool
        self.pages = {b.block_id for b in pool.blocks if b.ref_cnt == 0 and b.block_hash is not None}
        self.changed = set()
        queue = pool.free_block_queue
        remove = queue.remove
        insert = pool._insert_block_hash
        clear = pool._remove_cached_block_hashes
        reset = pool.reset_prefix_cache

        def release(operation):
            def record(blocks):
                result = operation(blocks)
                self.changed.update(b.block_id for b in blocks)
                return result
            return record

        def touch(block):
            result = remove(block)
            self.changed.add(block.block_id)
            return result

        def add_hash(block_hash_with_group_id, block, num_tokens):
            result = insert(block_hash_with_group_id, block, num_tokens)
            self.changed.add(block.block_id)
            return result

        def remove_hashes(block):
            result = clear(block)
            self.changed.add(block.block_id)
            return result

        def reset_pool():
            result = reset()
            if result:
                self.pages.clear()
            return result

        # Free and unpin enqueue only on the last release. A cached hit
        # removes its block from this queue. Fresh allocations are already
        # reported by the observer, including when caching is disabled.
        queue.append_n = release(queue.append_n)
        queue.prepend_n = release(queue.prepend_n)
        queue.remove = touch
        pool._insert_block_hash = add_hash
        pool._remove_cached_block_hashes = remove_hashes
        pool.reset_prefix_cache = reset_pool

    def count(self):
        # Read final native state once even if a page was released, reused
        # and hashed again between observations. Aliases count only once.
        for index in self.changed:
            block = self.pool.blocks[index]
            if block.ref_cnt == 0 and block.block_hash is not None:
                self.pages.add(index)
            else:
                self.pages.discard(index)
        self.changed.clear()
        return len(self.pages)


def _same_page_prefix(pages, known):
    """Callers check lengths and keep both the live IDs and snapshot alive."""
    checks = source_checks()
    if checks is None:
        return all(map(is_, pages, known))
    return checks.same_prefix(pages, known)


def _block_slot(block_type, name):
    fields = vars(block_type)
    if name not in fields:
        return None
    slot = fields[name]
    if (type(slot) is MemberDescriptorType and slot.__objclass__ is block_type
            and slot.__name__ == name):
        return slot
    return None


def _native_id_getter(view_type):
    """Only the original default method reads every block_id in group order."""
    source = view_type.get_block_ids
    if (type(source) is not FunctionType
            or source.__module__ != view_type.__module__
            or source.__qualname__ != view_type.__qualname__ + ".get_block_ids"
            or source.__code__.co_name != "get_block_ids"
            or source.__defaults__ != (False,) or source.__kwdefaults__ != {"group_ids": None}):
        return None
    code, defaults = source.__code__, source.__defaults__

    def current(getter):
        if getter is not source or source.__code__ is not code or source.__defaults__ is not defaults:
            return False
        options = source.__kwdefaults__
        return (type(options) is dict and len(options) == 1
                and "group_ids" in options and options["group_ids"] is None)

    return current


def _native_page_matcher(view_type, block_type):
    """Check the public single-group vLLM 0.30 allocation in place."""
    checks = source_checks()
    slot = _block_slot(block_type, "block_id")
    current = _native_id_getter(view_type)
    if checks is None or slot is None or current is None:
        return None
    same_slots = checks.same_slots

    def matches(view, getter, known):
        if (type(view) is not view_type or type(getter) is not MethodType
                or getter.__self__ is not view or not current(getter.__func__)):
            return False
        groups = view.blocks
        return type(groups) is tuple and len(groups) == 1 and same_slots(groups[0], known, slot)

    return matches


def _native_group_reader(views, coordinators, group_type, block_type):
    """Bind the pinned 0.30 single-group lookup for one side of schedule().

    KVCacheManager.get_blocks wraps the coordinator's current allocation
    in KVCacheBlocks, using the shared empty view for an absent or empty
    list. Only the unmodified readers allow inspecting that list directly.
    """
    manager_type, view_type = views.KVCacheManager, views.KVCacheBlocks
    coordinator_type = coordinators.UnitaryKVCacheCoordinator
    checks = source_checks()
    slot = _block_slot(block_type, "block_id")
    current_ids = _native_id_getter(view_type)
    if checks is None or slot is None or current_ids is None:
        return None
    methods = []
    for owner, name in ((manager_type, "get_blocks"),
                        (coordinators.KVCacheCoordinator, "get_blocks"),
                        (manager_type, "create_kv_cache_blocks")):
        if name not in vars(owner):
            return None
        source = vars(owner)[name]
        if (type(source) is not FunctionType or source.__module__ != owner.__module__
                or source.__qualname__ != owner.__qualname__ + "." + name
                or source.__code__.co_name != name or source.__defaults__ is not None
                or source.__kwdefaults__ is not None):
            return None
        methods.append((source, source.__code__))
    (get_blocks, get_code), (get_groups, group_code), (create, create_code) = methods
    init = view_type.__init__
    if type(init) is not FunctionType or view_type.__new__ is not object.__new__:
        return None
    init_code = init.__code__
    same_slots = checks.same_slots

    def allocation_source(control):
        manager = control.scheduler.kv_cache_manager
        empty = control._empty_kv_blocks
        if (type(manager) is not manager_type or type(manager.coordinator) is not coordinator_type
                or views.KVCacheBlocks is not view_type or view_type.__new__ is not object.__new__
                or view_type.__init__ is not init or init.__code__ is not init_code
                or type(empty) is not view_type or manager.empty_kv_cache_blocks is not empty
                or not current_ids(view_type.get_block_ids)):
            return None
        coordinator = manager.coordinator
        groups = coordinator.single_type_managers
        if (type(groups) is not tuple or len(groups) != 1 or type(groups[0]) is not group_type
                or "get_blocks" in manager.__dict__ or "get_blocks" in coordinator.__dict__
                or "create_kv_cache_blocks" in manager.__dict__):
            return None
        readers = manager.get_blocks, coordinator.get_blocks, manager.create_kv_cache_blocks
        for (source, code), owner, method in zip(methods, (manager, coordinator, manager), readers):
            if (type(method) is not MethodType or method.__self__ is not owner
                    or method.__func__ is not source or source.__code__ is not code
                    or source.__defaults__ is not None or source.__kwdefaults__ is not None):
                return None
        group, = groups
        table = group.req_to_blocks
        if type(table) is not defaultdict or table.default_factory is not list:
            return None
        return manager, coordinator, groups, group, table, empty

    def plain_fields(cls, *names):
        return (cls.__getattribute__ is object.__getattribute__
                and all("__getattr__" not in vars(base)
                        and all(name not in vars(base) for name in names)
                        for base in cls.__mro__))

    def checked_empty_view(control, manager, empty):
        # A dynamic getter could return different null IDs for two missing
        # requests. Only plain native fields can serve the whole sequence.
        if (control._checked_empty_groups is None
                or not plain_fields(view_type, "blocks")
                or empty.blocks is not control._checked_empty_groups
                or not plain_fields(manager_type, "block_pool", "empty_kv_cache_blocks", "coordinator")
                or not plain_fields(coordinator_type, "single_type_managers")
                or not plain_fields(group_type, "req_to_blocks")):
            return False
        pool = manager.block_pool
        if not plain_fields(type(pool), "null_block"):
            return False
        null = pool.null_block
        return (type(null) is block_type and plain_fields(block_type)
                and _block_slot(block_type, "block_id") is slot and type(null.block_id) is int)

    def bind(control, check_integer):
        source = allocation_source(control)
        if source is None:
            return None
        query = control._block_ids
        manager, coordinator, groups, group, table, empty = source

        def read(request_id, *, observer):
            # Check class and instance bindings by identity. A replacement
            # callable can define its own equality, even within this batch.
            if (type(request_id) is not str or observer is None or _BYPASS_REUSE.get()
                    or control.scheduler.kv_cache_manager is not manager
                    or manager.coordinator is not coordinator or coordinator.single_type_managers is not groups
                    or group.req_to_blocks is not table or "get_blocks" in manager.__dict__
                    or "get_blocks" in coordinator.__dict__ or "create_kv_cache_blocks" in manager.__dict__
                    or manager_type.get_blocks is not get_blocks or get_blocks.__code__ is not get_code
                    or coordinator_type.get_blocks is not get_groups or get_groups.__code__ is not group_code
                    or manager_type.create_kv_cache_blocks is not create or create.__code__ is not create_code):
                return query(request_id, observer=observer)
            # A missing row is unallocated. Never insert into the native
            # defaultdict or infer emptiness from the request status.
            if request_id in table:
                pages = table[request_id]
                if type(pages) is not list:
                    return query(request_id, observer=observer)
            else:
                pages = ()
            if not pages:
                if (manager.empty_kv_cache_blocks is empty and control._checked_empty_groups is not None
                        and empty.blocks is control._checked_empty_groups):
                    check_integer(manager.block_pool.null_block.block_id, "KV null block ID")
                    return ((),)
            elif (request_id in observer._checked_positions and views.KVCacheBlocks is view_type
                  and view_type.__init__ is init and init.__code__ is init_code
                  and current_ids(view_type.get_block_ids)):
                previous = observer._checked_positions[request_id]
                if same_slots(pages, previous[0], slot):
                    check_integer(manager.block_pool.null_block.block_id, "KV null block ID")
                    return previous
            return query(request_id, observer=observer)

        def missing_tail(tail):
            # The caller checked all request IDs are plain strings. A leading
            # row could have required an arbitrary public lookup. Recheck
            # the bindings and the live empty view after those reads.
            current = allocation_source(control)
            return (current is not None and all(map(is_, source, current))
                    and control._kv_observer is not None and not _BYPASS_REUSE.get()
                    and all(type(rid) is str for rid in table)
                    and table.keys().isdisjoint(tail)
                    and checked_empty_view(control, manager, empty))

        def checked_prefix(ids):
            # With only ordinary fields, exact keys and native slots, there
            # is no per-row callback that can change the reader bindings.
            # Stop at the first changed group. A public lookup can change
            # the manager or any following group, so never resume past it.
            result = {}
            observer = control._kv_observer
            if (type(observer) is not NativeBlockObserver or _BYPASS_REUSE.get()
                    or not plain_fields(NativeBlockObserver, "_checked_positions")
                    or not plain_fields(type(control.scheduler), "kv_cache_manager")):
                return result
            checked = observer._checked_positions
            # Finished requests may still be present until decision() retires
            # their snapshots. Each requested ID must match its own live list.
            if (type(checked) is not dict or len(checked) < len(ids)
                    or not checked_empty_view(control, manager, empty)
                    or not all(type(key) is str for key in checked)
                    or not all(type(key) is str for key in table)):
                return result
            current = allocation_source(control)
            if current is None or not all(map(is_, source, current)):
                return result
            for rid in ids:
                if type(rid) is not str or rid in result or rid not in table or rid not in checked:
                    break
                previous = checked[rid]
                if (type(previous) is not tuple or len(previous) != 1
                        or not same_slots(table[rid], previous[0], slot) or not previous[0]):
                    break
                result[rid] = previous
            return result

        # Table length only selects a possible split. A waiting receiver
        # anywhere in the queue can already own pages.
        return read, len(table), missing_tail, checked_prefix

    return bind


def _check_page_pins(blocks, page_ids, message):
    for index in page_ids:
        if blocks[index].ref_cnt <= 0:
            raise RuntimeError(message)


def _page_pin_checker(blocks):
    # Bind once per observation. The slot is checked against the actual
    # block type in both pools, and every current reference is read.
    if type(blocks) is not list or not blocks or _BYPASS_REUSE.get():
        return _check_page_pins
    slot = _block_slot(type(blocks[0]), "ref_cnt")
    checks = source_checks()
    if slot is None or checks is None:
        return _check_page_pins
    positive = checks.positive_slots

    def check(pool, page_ids, message):
        if not positive(pool, page_ids, slot):
            _check_page_pins(pool, page_ids, message)

    return check


class NativeBlockObserver:
    """Read physical occupancy and observe real allocator replacement decisions."""

    def __init__(self, scheduler, cpu_owners, group_tokens):
        self.scheduler = scheduler
        self.group_tokens = group_tokens
        self.block_tokens = group_tokens[0]
        self.gpu_owners = {}
        self._checked_positions = {}
        self._shared_positions = {}
        self._destination_snapshot = None
        self.cpu_owners = cpu_owners
        self.recording = False
        self.admissions = []
        self.lookups = []
        self.placements = []
        self.decisions = []
        self.evictions = []
        self.blocked = []
        self.allocations = []
        self._reclaimable = None
        self.pools = {"hbm": scheduler.kv_cache_manager.block_pool}
        if scheduler.connector is not None:
            self.pools["host"] = scheduler.connector.scheduler_manager.cpu_block_pool
        self.draft = DraftKVValidity(self.block_tokens)
        self._observe_replacement("hbm", self.gpu_owners)
        if "host" in self.pools:
            self._observe_replacement("host", cpu_owners)
        manager = scheduler.kv_cache_manager
        lookup = manager.get_computed_blocks
        allocate = manager.allocate_slots

        def observe_lookup(request):
            result = lookup(request)
            if not self.recording:
                return result
            blocks, tokens = result[:2]
            pages = [page for group in blocks.blocks for page in group if not page.is_null]
            # vLLM can return a page assigned earlier in *this* schedule.
            # Keep that intra-batch reuse distinct from a preexisting hit.
            record = dict(request_id=request.request_id, tokens=tokens, allocated=False,
                pages=[(b.block_id, self.gpu_owners[b.block_id][0]
                        if b.block_id in self.gpu_owners else None) for b in pages])
            if len(self.group_tokens) > 1 and manager.block_pool.enable_caching:
                # Independent candidates are diagnostic. Only the native
                # joint lookup followed by successful allocation is a hit.
                maximum = request.num_tokens - 1
                _, lengths = manager.coordinator.find_longest_cache_hit_per_group(
                    request.block_hashes, maximum)
                details = [dict(group_index=i, hbm_candidate_tokens=length,
                    hbm_pages=[b.block_id for b in group if not b.is_null])
                    for i, (length, group) in enumerate(zip(lengths, blocks.blocks, strict=True))]
                if scheduler.connector is not None:
                    connector = scheduler.connector.scheduler_manager
                    if tokens % connector.block_size == 0:
                        suffix = request.block_hashes[tokens // connector.hash_block_size:]
                        _, lengths = connector.cpu_coordinator.find_longest_cache_hit_per_group(
                            suffix, maximum - tokens)
                        for detail, length in zip(details, lengths, strict=True):
                            detail["host_candidate_suffix_tokens"] = length
                record["groups"] = details
                if any(owner is None for _, owner in record["pages"]):
                    record["page_starts"] = [(b.block_id, logical * size)
                        for size, group in zip(self.group_tokens, blocks.blocks, strict=True)
                        for logical, b in enumerate(group) if not b.is_null]
            self.lookups.append(record)
            return result

        def observe_allocate(request, *args, **kwargs):
            result = allocate(request, *args, **kwargs)
            if self.recording:
                if result is None:
                    self.blocked.append(dict(request_id=request.request_id, reason="allocate_slots",
                        hbm_free=manager.block_pool.get_num_free_blocks()))
                elif self.lookups and self.lookups[-1]["request_id"] == request.request_id:
                    self.lookups[-1]["allocated"] = True
            return result

        manager.get_computed_blocks = observe_lookup
        manager.allocate_slots = observe_allocate

    def _forget_gpu_page(self, page):
        owner, _, _ = self.gpu_owners.pop(page)
        if page not in self._shared_positions:
            if owner in self._checked_positions:
                del self._checked_positions[owner]
            return
        # All aliases were checked at this same logical position. A page
        # can be recycled under the same numeric ID before the next read.
        index = self._shared_positions.pop(page)
        readers = [rid for rid, (pages,) in self._checked_positions.items()
                   if index < len(pages) and pages[index] == page]
        for rid in readers:
            del self._checked_positions[rid]

    def _observe_replacement(self, tier, owners):
        pool = self.pools[tier]
        if not pool.enable_caching:
            # BlockPool bypasses eviction entirely without prefix hashing.
            # Recycle only fresh allocations, never a retained page or hit.
            allocate = pool.get_new_blocks

            def observe_allocate(num_blocks):
                blocks = allocate(num_blocks)
                for block in blocks:
                    self.draft.recycle(tier, block.block_id)
                    if block.block_id in owners:
                        if tier == "hbm":
                            self._forget_gpu_page(block.block_id)
                        else:
                            del owners[block.block_id]
                    if self.recording:
                        self.allocations.append((tier, block.block_id))
                return blocks

            pool.get_new_blocks = observe_allocate
            return
        evict = pool._maybe_evict_cached_block

        def observe(block):
            removed = evict(block)
            self.draft.recycle(tier, block.block_id)
            if self.recording:
                self.allocations.append((tier, block.block_id))
            if removed and self.recording:
                if block.block_id not in owners:
                    raise RuntimeError(f"native {tier} eviction has no page provenance")
                request_id, start, _ = owners[block.block_id]
                self.evictions.append((tier, block.block_id, request_id, start))
            if tier == "hbm" and block.block_id in owners:
                self._forget_gpu_page(block.block_id)
            return removed

        pool._maybe_evict_cached_block = observe

    def remember(self, request_id, groups):
        if len(self.group_tokens) > 1:
            null_id = self.pools["hbm"].null_block.block_id
            for group, (pages, tokens) in enumerate(zip(groups, self.group_tokens, strict=True)):
                for index, page in enumerate(pages):
                    if page == null_id:
                        continue
                    if page not in self.gpu_owners:
                        self.gpu_owners[page] = request_id, index * tokens, group
                    elif self.gpu_owners[page][1:] != (index * tokens, group):
                        raise RuntimeError("shared GPU page changed logical block position or group")
            return
        pages, = groups
        immutable = type(groups) is tuple and type(pages) is tuple
        if immutable and not pages:
            return
        start = 0
        if request_id in self._checked_positions and not _BYPASS_REUSE.get():
            previous = self._checked_positions[request_id]
            if groups is previous:
                return
            # An append keeps the positions of every unchanged page. Any
            # reassignment invalidates all proofs involving the page.
            known, = previous
            if immutable and len(known) < len(pages) and _same_page_prefix(pages, known):
                start = len(known)
        for index, page in enumerate(pages[start:] if start else pages, start):
            if type(page) is not int:
                immutable = False
            if page not in self.gpu_owners:
                self.gpu_owners[page] = request_id, index * self.block_tokens, 0
            else:
                owner, start_token, _ = self.gpu_owners[page]
                if start_token != index * self.block_tokens:
                    raise RuntimeError("shared GPU page changed logical block position")
                if immutable and owner is not request_id:
                    # Keep at most one index per physical page, even after
                    # a reader departs. Replacement retires this entry.
                    self._shared_positions[page] = index
        # With positive block size, the position check also proves uniqueness.
        if immutable and pages and self.block_tokens > 0 and not _BYPASS_REUSE.get():
            self._checked_positions[request_id] = groups

    def decision(self, output, before, after, loads, stores, preempted):
        # Only requests with observed pages can lose a snapshot. Most
        # decisions keep them all, even with a long list of waiting IDs.
        observed = self._checked_positions.keys()
        if not observed <= after.keys():
            for request_id in observed - after.keys():
                del self._checked_positions[request_id]
        if not self.recording:
            return
        metadata = output.kv_connector_metadata
        self.decisions.append({
            "before": before, "after": after,
            "batch": dict(output.num_scheduled_tokens),
            "preempted": sorted(preempted),
            "load_event": metadata.load_event if metadata is not None else -1,
            "store_event": metadata.store_event if metadata is not None else -1,
            "load_keys": [event.ready_event for event in loads],
            "store_keys": [event.ready_event for event in stores if event.action is KVCacheAction.STORE],
            "load_pairs": (list(zip(metadata.load_gpu_blocks, metadata.load_cpu_blocks, strict=True))
                           if metadata is not None else []),
            "store_pairs": (list(zip(metadata.store_gpu_blocks, metadata.store_cpu_blocks, strict=True))
                            if metadata is not None else []),
        })

    def _track_free_pages(self):
        self._reclaimable = {name: _ReclaimablePages(pool) for name, pool in self.pools.items()}
        self._observed_pages = {name: index.changed for name, index in self._reclaimable.items()}

    def _pool_state(self, name, pool):
        usable = pool.num_gpu_blocks - 1
        free = pool.get_num_free_blocks()
        bypass = _BYPASS_REUSE.get()
        if self._reclaimable is not None and not bypass:
            reclaimable = self._reclaimable[name].count()
        else:
            pages = pool.blocks if bypass else map(pool.blocks.__getitem__, self._observed_pages[name])
            reclaimable = sum(b.ref_cnt == 0 and b.block_hash is not None for b in pages)
        referenced = usable - free
        if not 0 <= reclaimable <= free <= usable:
            raise RuntimeError("native pool accounting exceeds usable capacity")
        return dict(usable=usable, referenced=referenced, reclaimable=reclaimable,
                    occupied=referenced+reclaimable, unused=free-reclaimable)

    def _destination_pages(self, reservations):
        """Recheck every D-side allocation before sharing the last page sets."""
        previous = self._destination_snapshot
        self._destination_snapshot = None
        blocks = self.pools["hbm"].blocks
        checks = None if _BYPASS_REUSE.get() else source_checks()
        slot = _block_slot(type(blocks[0]), "block_id") if type(blocks) is list and blocks else None
        reusable = checks is not None and slot is not None
        old = previous[0] if previous is not None and reusable else {}
        unchanged = bool(old) and tuple(old) == tuple(reservations)
        rows = {}
        for rid, (hbm, _) in reservations.items():
            pages, = self.scheduler.kv_cache_manager.get_blocks(rid).blocks
            split = hbm // self.block_tokens
            if rid in old and type(split) is int:
                prefix, ids = old[rid]
                if split == prefix and checks.same_slots(pages, ids, slot):
                    rows[rid] = old[rid]
                    continue
            unchanged = False
            # Preserve the native split and the order of both slices. Only
            # exact integer IDs can prove the next observation's membership.
            local = tuple(page.block_id for page in pages[:split])
            ids = local + tuple(page.block_id for page in pages[split:])
            rows[rid] = len(local), ids
            if reusable and (type(rid) is not str or type(split) is not int
                             or type(pages) is not list or not checks.int_tuple(ids)):
                reusable = False
        if unchanged:
            self._destination_snapshot = previous
            return previous[1]
        local_ids, reserved = set(), set()
        for prefix, ids in rows.values():
            local_ids.update(ids[:prefix])
            reserved.update(ids[prefix:])
        # The full destination is only counted or traversed for pin checks.
        result = len(local_ids), frozenset(reserved), tuple(local_ids | reserved)
        if reusable:
            self._destination_snapshot = rows, result
        return result

    def snapshot(self, retained, reservations):
        # Older pools journal fresh allocations but lack the 0.30 hash and
        # queue operations. Check every previously used page in that case.
        if not self.recording and self._reclaimable is None:
            self._observed_pages = {
                name: {b.block_id for b in pool.blocks if b.ref_cnt or b.block_hash is not None}
                for name, pool in self.pools.items()}
        self.recording = True
        for name, page in self.allocations:
            self._observed_pages[name].add(page)
        state = {name: self._pool_state(name, pool) for name, pool in self.pools.items()}
        # All counts are physical pages. A D-side Host read is also part
        # of the handoff reservation. Only the union consumes extra space.
        held = {page.block_id for pages in retained.values() for page in pages}
        if reservations:
            local_count, reserved, destination = self._destination_pages(reservations)
            handoff = held.union(destination) if held else destination
        else:
            self._destination_snapshot = None
            local_count, reserved, handoff = 0, frozenset(), held
        state["hbm"].update(pd_source_pinned=len(held), pd_local_pinned=local_count,
                            pd_reserved=len(reserved))
        h2d, d2h = set(), set()
        gpu_blocks = self.pools["hbm"].blocks
        check_pins = _page_pin_checker(gpu_blocks)
        manager = (self.scheduler.connector.scheduler_manager if "host" in self.pools else None)
        if manager is not None:
            stores = list(manager._store_event_to_blocks.values())
            stores.extend(manager._pending_finished_stores)
            reads = [load.transfer_meta for load in manager._reqs_to_load.values()]
            writes, host_reads = set(), set()
            host_destinations = gpu_destinations = 0
            for transfer in stores:
                d2h.update(transfer.gpu_block_ids)
                writes.update(transfer.cpu_block_ids)
                host_destinations += len(transfer.cpu_block_ids)
            for transfer in reads:
                h2d.update(transfer.gpu_block_ids)
                host_reads.update(transfer.cpu_block_ids)
                gpu_destinations += len(transfer.gpu_block_ids)
            if (len(writes) != host_destinations or len(h2d) != gpu_destinations
                    or not writes.isdisjoint(host_reads) or not h2d.isdisjoint(d2h)):
                raise RuntimeError("native copy destinations conflict with other active copies")
            state["host"].update(write_reserved=len(writes), reserved=len(writes),
                                 read_pinned=len(host_reads))
            if len(writes) + len(host_reads) > state["host"]["referenced"]:
                raise RuntimeError("copy destinations lost their native pins")
            cpu_blocks = self.pools["host"].blocks
            copy_error = "native copy lost its source or destination pin"
            for transfer in stores + reads:
                check_pins(gpu_blocks, transfer.gpu_block_ids, copy_error)
                check_pins(cpu_blocks, transfer.cpu_block_ids, copy_error)
        # Copy directions are disjoint and every endpoint was checked above.
        # A handoff can still overlap either direction on the same GPU page.
        reserved_count = len(reserved | h2d) if reserved and h2d else len(reserved) + len(h2d)
        state["hbm"].update(read_reserved=len(h2d), reserved=reserved_count, write_pinned=len(d2h))
        # The sum bounds the distinct pins. Only resolve overlap when it
        # could change the capacity check. Still verify each live page.
        pin_bound = len(handoff) + len(h2d) + len(d2h)
        referenced = state["hbm"]["referenced"]
        gpu_error = "native copy or PD handoff lost its GPU pin"
        if pin_bound > referenced and len(h2d.union(d2h, handoff)) > referenced:
            raise RuntimeError(gpu_error)
        if handoff:
            check_pins(gpu_blocks, tuple(handoff), gpu_error)
        if len(self.group_tokens) > 1 and self.pools["hbm"].enable_caching:
            # Count each physical row once, including reclaimable cached
            # rows. A pending CPU write has no completed Host owner yet.
            pending = {}
            if manager is not None:
                pending = {cpu: self.gpu_owners[gpu][2] for transfer in stores
                           for gpu, cpu in zip(transfer.gpu_block_ids, transfer.cpu_block_ids, strict=True)}
            for tier, pool in self.pools.items():
                owners = self.gpu_owners if tier == "hbm" else self.cpu_owners
                counts = [0] * len(self.group_tokens)
                for page in pool.blocks:
                    if page.is_null or not page.ref_cnt and page.block_hash is None:
                        continue
                    page_id = page.block_id
                    index = pending[page_id] if tier == "host" and page_id in pending else owners[page_id][2]
                    counts[index] += 1
                if sum(counts) != state[tier]["occupied"]:
                    raise RuntimeError("native cache group occupancy disagrees with physical pool")
                state[tier]["occupied_pages_by_group"] = counts
        state["evictions"] = self.evictions
        state["admissions"] = self.admissions
        state["allocations"] = self.allocations
        state["blocked"] = self.blocked
        state["decisions"] = self.decisions
        state["placements"] = self.placements
        for lookup in self.lookups:
            lookup["pages"] = [(page, owner if owner is not None else self.gpu_owners[page][0],
                                "resident" if owner is not None else "same_batch")
                               for page, owner in lookup["pages"]]
        state["lookups"] = self.lookups
        self.lookups = []
        self.admissions = []
        self.placements = []
        self.decisions = []
        self.evictions = []
        self.blocked = []
        self.allocations = []
        return state
