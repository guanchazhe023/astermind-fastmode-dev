"""Incremental session-residency observer for the append-only vLLM page list.

The scheduler remains the sole owner of hashes, allocations, evictions and
admission. This observer only replaces repeated scans in SessionResidency.drain.
"""

from collections import Counter

from astermind.engine.compute.session_residency import SessionResidency


class Frontier(SessionResidency):
    def __init__(self, control, *, check=False):
        if control.residency is not None or not control.pool.enable_caching:
            raise ValueError("needs a fresh cache-aware control plane")
        super().__init__(control)
        self.check = check
        self.stats = Counter()
        self.saved = {}
        self.disabled = False

    def on_block_evicted(self, block):
        owner = self.owners.get(block.block_id)
        if owner is not None:
            self.saved.pop(owner, None)
            self.stats["invalidated"] += 1
        super().on_block_evicted(block)

    def reset(self):
        self.saved.clear()
        self.stats["reset"] += 1
        super().reset()

    def drain(self):
        c = self.control
        if self.disabled or c.pool.metrics_collector is not self:
            self.disabled = True
            self.stats["native_fallback"] += 1
            return super().drain()
        width = c.config.kv_block_size_tokens
        changes = []
        for sid in sorted(self.dirty):
            context, computed, hashes, finished = self.rows[sid]
            limit = min(len(hashes), computed // width)
            prev = self.saved.get(sid)
            pages = self.pages.get(sid)
            # vLLM v1 Request.update_block_hashes extends this same list. A
            # different request/list or retraction cannot inherit the proof.
            if (
                not pages
                or prev is None
                or prev[0] != context
                or prev[1] is not hashes
                or limit < len(pages)
                or prev[2] > computed
                or type(hashes) is not list
            ):
                self.stats["restart"] += 1
                for bid in self.pages.pop(sid, ()):
                    if self.owners.get(bid) == sid:
                        del self.owners[bid]
                pages = []
            self.stats["reports"] += 1
            self.stats["prefix_pages_skipped"] += len(pages)
            for j in range(len(pages), limit):
                self.stats["examined"] += 1
                ready = c._ready_block(hashes[j])
                if ready is None:
                    break  # retry an unpublished page at the next boundary
                bid = ready.block_id
                # Each symbolic chain is salted with its own session ID.
                if bid in self.owners and self.owners[bid] != sid:
                    raise RuntimeError("inconsistent cross-session ownership")
                pages.append(bid)
                self.owners[bid] = sid
            resident = width * len(pages)
            if self.check:
                native = c.resident_pages(hashes, computed)
                self.stats["compared"] += 1
                if (resident, pages) != native:
                    raise RuntimeError("incremental resident prefix differs from native scan")
            if pages:
                self.pages[sid] = pages
                self.saved[sid] = (context, hashes, computed)
            else:
                self.saved.pop(sid, None)
                if finished:
                    del self.rows[sid]
            changes.append((sid, context, computed, resident, len(pages) * c.bytes_per_page))
        self.dirty.clear()
        return changes
