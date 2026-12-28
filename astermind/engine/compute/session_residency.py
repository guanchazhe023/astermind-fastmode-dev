"""Observe native page reuse without changing the scheduler or forwarding pages."""


class SessionResidency:
    """Publish only changed session frontiers at the existing worker boundary."""

    def __init__(self, control):
        self.control = control
        self.rows = {}
        self.dirty = set()
        self.owners = {}
        self.pages = {}
        pool = control.pool
        self.previous = getattr(pool, "metrics_collector", None)
        pool.metrics_collector = self

    def on_block_allocated(self, block):
        if self.previous:
            self.previous.on_block_allocated(block)

    def on_block_accessed(self, block):
        if self.previous:
            self.previous.on_block_accessed(block)

    def on_block_evicted(self, block):
        owner = self.owners.pop(block.block_id, None)
        if owner is not None:
            self.dirty.add(owner)
        if self.previous:
            self.previous.on_block_evicted(block)

    def reset(self):
        self.dirty.update(self.rows)
        if self.previous:
            self.previous.reset()

    def completed(self, step):
        control = self.control
        for rid in step.generated_tokens:
            history = control.histories.get(rid)
            if history is None:
                continue
            request = control.scheduler.requests[rid]
            sid = history["session_id"]
            self.rows[sid] = (history["context_id"], request.num_computed_tokens,
                              request.block_hashes, rid in step.finished_request_ids)
            self.dirty.add(sid)

    def drain(self):
        control = self.control
        changes = []
        for sid in sorted(self.dirty):
            context, computed, hashes, finished = self.rows[sid]
            for bid in self.pages.pop(sid, ()):
                if self.owners.get(bid) == sid:
                    del self.owners[bid]
            resident, pages = control.resident_pages(hashes, computed)
            if pages:
                self.pages[sid] = pages
                for bid in pages:
                    self.owners[bid] = sid
            changes.append((sid, context, computed, resident, len(pages) * control.bytes_per_page))
            if not resident and finished:
                del self.rows[sid]
        self.dirty.clear()
        return changes
