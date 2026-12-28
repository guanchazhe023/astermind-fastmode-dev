"""Engine-owned session frontiers, admission credits and in-flight reservations."""
from collections import Counter
from dataclasses import dataclass, asdict


@dataclass(slots=True)
class Frontier:
    context_id: str
    computed_tokens: int
    resident_prefix_tokens: int
    bytes_per_rank: int
    updated_ticks: int
    origin: str = "native"


class SessionKV:
    def __init__(self, cells):
        self.rows = {key: {} for key in cells}
        self.pending = {}
        self.reserved = Counter()
        self.ready = Counter()
        self.epochs = {}

    def observe(self, cell, updates, at):
        rows = self.rows[cell]
        for sid, ctx, computed, tokens, size in updates:
            old = rows.get(sid)
            if old and old.origin == "delivered":
                if ctx == old.context_id:
                    continue  # delayed eviction of a prior local copy
                self.ready[cell] -= old.bytes_per_rank
            if old and old.origin == "moved" and ctx == old.context_id:
                continue
            rows[sid] = Frontier(ctx, computed, tokens, size, at.ticks)

    def view(self, cell=None, session=None):
        result = {}
        for key in ([cell] if cell is not None else self.rows):
            data = result[key] = {}
            rows = self.rows[key]
            ids = rows.keys() if session is None else ([session] if session in rows else [])
            for sid in ids:
                row = rows[sid]
                data[sid] = dict(asdict(row), state="resident" if row.resident_prefix_tokens else "cold")
            for spec, _, _, _ in self.pending.values():
                if key not in (spec.source_cell, spec.target_cell) or session not in (None, spec.session_id):
                    continue
                row = data.setdefault(spec.session_id, dict(context_id=spec.context_id,
                    resident_prefix_tokens=0, computed_tokens=0, bytes_per_rank=0))
                row.update(state="sending" if key == spec.source_cell else "receiving", migration=spec.id)
        return result

    def admission(self, cell, request, history):
        if history is None:
            return None
        sid = request.session_id
        epoch = self.epochs.get((cell, sid))
        if epoch:
            history = dict(history, cache_epoch=epoch)
        row = self.rows[cell].get(sid)
        if row and row.origin == "delivered" and row.context_id == request.parent_context_id:
            history = dict(history, ready_prefix_tokens=row.resident_prefix_tokens)
        return history

    def reserve(self, spec, target):
        source, dest, sid = spec.source_cell, spec.target_cell, spec.session_id
        if any(s.session_id == sid and {s.source_cell, s.target_cell} & {source, dest}
               for s, *_ in self.pending.values()):
            raise ValueError("session already transferring")
        row = self.rows[source].get(sid)
        if not row or row.context_id != spec.context_id or not row.resident_prefix_tokens:
            raise ValueError("source has no ready complete prefix for this context")
        current = self.rows[dest].get(sid)
        # Migrating sessions use a single declared linear history. A Cell
        # that served an earlier turn can already hold its shorter prefix.
        if current and current.context_id != spec.context_id and current.computed_tokens > row.computed_tokens:
            raise ValueError("target already holds a newer context")
        present = current.bytes_per_rank if current else 0
        size = max(0, row.bytes_per_rank - present)
        if not self.fits(target, size):
            return None
        self.reserved[dest] += size
        self.pending[spec.id] = spec, row, current, size
        return size

    def fits(self, target, size=0):
        cfg = target.backend.config
        capacity = (cfg.num_kv_blocks - 1) * cfg.kv_block_size_tokens * cfg.kv_bytes_per_token
        key = target.cell_id
        return target._kv_bytes + self.reserved[key] + self.ready[key] + size <= capacity

    def cancel(self, identity):
        item = self.pending.pop(identity, None)
        if item:
            self.reserved[item[0].target_cell] -= item[3]

    def commit(self, identity, target, at):
        spec, row, previous, size = self.pending[identity]
        source, dest, sid = spec.source_cell, spec.target_cell, spec.session_id
        if (self.rows[source].get(sid) != row or self.rows[dest].get(sid) != previous
                or not self.fits(target)):
            raise ValueError("KV residency or capacity changed during transfer")
        self.cancel(identity)
        if size or (previous is not None and previous.context_id != row.context_id):
            if previous and previous.origin == "delivered":
                self.ready[dest] -= previous.bytes_per_rank
            self.rows[dest][sid] = Frontier(row.context_id, row.resident_prefix_tokens,
                                            row.resident_prefix_tokens, row.bytes_per_rank, at.ticks, "delivered")
            self.ready[dest] += row.bytes_per_rank
        move = spec.mode == "move"
        if move:
            if row.origin == "delivered":
                self.ready[source] -= row.bytes_per_rank
            self.rows[source][sid] = Frontier(row.context_id, row.computed_tokens, 0, 0, at.ticks, "moved")
            # Stale reclaimable pages must never hit on subsequent admissions.
            self.epochs[source, sid] = self.epochs.get((source, sid), 0) + 1
        blocks = row.resident_prefix_tokens // target.backend.config.kv_block_size_tokens
        return dict(removed_blocks=blocks if move else 0, retained_blocks=0 if move else blocks)
