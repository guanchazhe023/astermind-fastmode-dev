"""Compact execution for private, strict-table request workers only."""
from dataclasses import dataclass

from astermind.engine.clock import Time
from .cell_compute import TimedCall
from .fast_mode.live import LiveGraph, LiveSchedule


@dataclass(frozen=True, slots=True)
class IndexedDAG:
    """Resource edges and FIFO order for an Engine with full event records."""
    edges: tuple
    successors: tuple
    counts: tuple
    roots: tuple
    slots: tuple

    @classmethod
    def compile(cls, kernels, edges):
        successors = [[] for _ in kernels]
        counts = [0] * len(kernels)
        roots, ordered = [], []
        for i, parents, position, count in edges:
            if not parents:
                roots.append(i)
            counts[i] = len(parents)
            for p in parents:
                successors[p].append(i)
            # All IDs receive the same step prefix. Lexical order of the
            # suffixes is the original public dependency order.
            deps = tuple(sorted(parents, key=lambda p: kernels[p][0]))
            ordered.append((i, deps, position, count))
        return cls(tuple(ordered), tuple(map(tuple, successors)), tuple(counts), tuple(roots),
                   tuple(kernel[-1] for kernel in kernels))


@dataclass(frozen=True, slots=True)
class IndexedSchedule:
    indexed: IndexedDAG
    keys: tuple
    service_ticks: tuple = ()

    def __len__(self):
        return len(self.keys)

    def __iter__(self):
        keys = self.keys
        for i, parents, position, count in self.indexed.edges:
            yield keys[i], [keys[j] for j in parents], position, count


@dataclass(frozen=True, slots=True)
class TableSchedule(LiveSchedule):
    tape: object

    def start(self, executor, step_id, pool_name, execution, calls, state, publish):
        clock = executor.loop
        private = executor.comm.private
        if self.tape is not None:
            # Frame-local services retain contention within each collective.
            # The proof below excludes simultaneous independent transfers.
            elapsed = private.duration(self, executor, step_id, pool_name, execution, calls, tape=self.tape)
            if elapsed is not None:
                clock.schedule(Time.from_ticks(clock.now_s.ticks + elapsed), 1,
                               "batch:complete", publish, owner_id=executor.cell_id)
                return

            recipe = private.ordered.get(id(self.program))
            if recipe is not None and recipe.graph is self.program:
                # The frame ends inside a proven chain, or the total no
                # longer fits in int64. Resume in unbounded integer ticks.
                self._chain(executor, step_id, pool_name, execution, calls, state, publish)
                return

        # Concurrent transfers require live ISLsim. Match
        # RuntimeBatchExecutor's exact FIFO order and priorities on every tie.
        graph = self.program
        pending = list(graph.counts)
        remaining = len(pending)
        ops = {slot: executor._operator(calls[name], execution, step_id)
               for slot, name in self.ids.items()}

        def finish(i):
            nonlocal remaining
            if not state["alive"]:
                return
            remaining -= 1
            for child in graph.successors[i]:
                pending[child] -= 1
                if not pending[child]:
                    arm(child)
            if not remaining:
                clock.schedule(clock.now_s, 1, "batch:complete", publish, owner_id=executor.cell_id)

        def arm(i):
            def begin():
                if not state["alive"]:
                    return
                slot, occurrence, remote = graph.nodes[i]
                if remote:
                    identity = f"{executor.cell_id}/{pool_name}/{step_id}/{self.ids[slot]}/{occurrence}"
                    executor._submit_batch_task(state, ops[slot], lambda _: finish(i), identity)
                else:
                    when = Time.from_ticks(clock.now_s.ticks + self.services[slot])
                    clock.schedule(when, 1, "kernel:complete", lambda: finish(i))
            clock.schedule(clock.now_s, 3, "kernel:start", begin)
        for i in graph.roots:
            arm(i)

    def _chain(self, executor, step_id, pool_name, execution, calls, state, publish):
        """Walk a proven chain up to the next actual ISL boundary.

        Local branches have no externally visible effects. Every ISL node
        transitively depends on the previous one, so its release cannot
        precede our last live completion. Never quote beyond a frame fence.
        """
        from .fast_mode.relay import transfer_fields

        graph, clock = self.program, executor.loop
        private = executor.comm.private
        ready = [clock.now_s.ticks] * len(graph.nodes)

        def walk(i, completed=None, resumed=False):
            if not state["alive"]:
                return
            while i < len(ready):
                slot, occurrence, remote = graph.nodes[i]
                start = ready[i]
                if not remote:
                    end = start + self.services[slot]
                elif completed is not None:
                    end, completed = completed, None
                else:
                    fence = private.until
                    if fence is not None and start >= fence.ticks and not resumed:
                        # The Engine supplies the new frame before this wake.
                        clock.schedule(Time.from_ticks(start), 3, "kernel:start",
                                       lambda: walk(i, resumed=True))
                        return
                    key = self.ids[slot]
                    op = executor._operator(calls[key], execution, step_id)
                    wire = transfer_fields(op)
                    end = None
                    runtime = private.runtime
                    if (not (runtime.tasks or runtime.active or runtime.flows or runtime.isl.usage)
                            and (fence is None or start < fence.ticks)
                            and private._measure_fields({wire})):
                        end = start + private.samples[wire].elapsed
                    if (end is None or (fence is not None and end >= fence.ticks)
                            or (private.end is not None and end >= private.end.ticks)):
                        identity = f"{executor.cell_id}/{pool_name}/{step_id}/{key}/{occurrence}"

                        def submit():
                            executor._submit_batch_task(
                                state, op, lambda _: walk(i, clock.now_s.ticks), identity)

                        if resumed:
                            submit()
                        else:
                            clock.schedule(Time.from_ticks(start), 3, "kernel:start", submit)
                        return
                    private.operators += 1
                resumed = False
                for j in graph.successors[i]:
                    if ready[j] < end:
                        ready[j] = end
                ready[i] = end
                i += 1
            clock.schedule(Time.from_ticks(max(ready)), 1, "batch:complete", publish,
                           owner_id=executor.cell_id)

        walk(0)


@dataclass(frozen=True, slots=True)
class PrivateDAG:
    graph: LiveGraph
    transfers: tuple
    tape: object

    @classmethod
    def compile(cls, kernels, edges, nlocal, *, structures=None):
        if structures is not None:
            key = edges, nlocal, tuple(k[-1] for k in kernels)
            cached = structures.get(key)
            if cached is not None:
                source, tape, transfer_ids = cached
                # Live prices are keyed by graph identity in the Cell. Keep
                # a separate wrapper even when the dependency code is shared.
                graph = LiveGraph(source.nodes, source.successors, source.counts, source.roots)
                return cls(graph, tuple(kernels[i] for i in transfer_ids), tape)
        # Repeated local kernels read the same operand slot. Every transfer
        # has its own logical occurrence even for byte-identical messages.
        positions = {index: i for i, (index, *_) in enumerate(edges)}
        nodes, counts, roots, transfers = [], [], [], []
        successors = [[] for _ in edges]
        for i, (index, parents, _, _) in enumerate(edges):
            for parent in parents:
                j = positions[parent]
                if j >= i:
                    return None
                successors[j].append(i)
            if not parents:
                roots.append(i)
            counts.append(len(parents))
            slot = kernels[index][-1]
            remote = slot is None
            if remote:
                slot = nlocal + len(transfers)
                transfers.append(kernels[index])
            nodes.append((slot, -1, remote))
        if not transfers:
            return None
        graph = LiveGraph(tuple(nodes), tuple(map(tuple, successors)), tuple(counts), tuple(roots))
        from .fast_mode.cell_isl import OrderedServices
        tape = OrderedServices.compile_tape(graph)
        if structures is not None:
            transfer_ids = tuple(i for i, *_ in edges if kernels[i][-1] is None)
            structures[key] = graph, tape, transfer_ids
        return cls(graph, tuple(transfers), tape)

    def bind(self, step_id, durations):
        costs = tuple(durations) + (None,) * len(self.transfers)
        calls, ids = {}, {}
        for i, (suffix, pool, rank, kind, hw, transfer, _) in enumerate(self.transfers, len(durations)):
            key = step_id + ":" + suffix
            ids[i] = key
            calls[key] = TimedCall(key, pool, rank, kind, (), None, hw, transfer)
        return calls, TableSchedule(self.graph, costs, ids, self.tape)
