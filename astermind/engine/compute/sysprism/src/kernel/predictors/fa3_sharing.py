"""Replay the FA3 schedule's repeated panel and SS/EX2 dependencies.

All stage boundaries and service terms are issued by the FA3 schedule. Only
EX2 contention changes during the iterative solve. The numeric operands
belong to the current launch. Only integer dependency indices may outlive it.
"""
from array import array
import ctypes
from functools import lru_cache
import math
from operator import index

from astermind.engine.compute.sysprism.src.kernel._numeric import _library
from astermind.engine.compute.sysprism.src.kernel._service_program import _ADD, _MAX, _evaluator
from astermind.engine.compute.sysprism.src.kernel.prediction_cache import runtime_lru_cache


@runtime_lru_cache(maxsize=32, structural=True)
def _pair_instructions(edges, outputs, count):
    """Link unmasked pairs in order. Negative indices address live inputs."""
    nodes = len(edges) // 2
    if nodes * count > 16384:
        raise ValueError("FA3 panel pairs exceed the arithmetic workspace")
    code = array("i", [0])
    state = list(range(-nodes, len(outputs) - nodes))
    for _ in range(count):
        slots = state.copy()
        for i in range(len(outputs), nodes):
            left, right = edges[2*i:2*i+2]
            if left == -1:
                slots.append(i - nodes)
                continue
            destination = (len(code) - 1) // 3
            if right == -1:
                code.extend((_ADD, slots[left], i - nodes))
            elif right >= 0:
                code.extend((_MAX, slots[left], slots[right]))
            else:
                raise ValueError("ordinary FA3 panel pair cannot contain a sharing correction")
            slots.append(destination)
        state = [slots[index] for index in outputs]
    code[0] = nodes + (len(code) - 1) // 3
    code.extend(state)
    return code.tobytes()


@runtime_lru_cache(maxsize=12, structural=True)
def _repeated_indices(raw, lo, stride, scalar_stride, carries, capacity):
    """Relocate the integer body of a panel pair, independent of its services."""
    import numpy as np

    body = np.frombuffer(raw, dtype=np.intc)
    prior = body.copy()
    for a, b in carries:
        prior[body == a] = b
    repeats = np.arange(capacity, dtype=np.int32)[:, None]
    extra = prior + (prior >= lo) * repeats * np.int32(stride)
    extra += (body >= lo) * np.int32(stride)
    # Negative operands below -1 address the scalar correction vector.
    extra -= (body < -1) * (repeats + 1) * np.int32(scalar_stride)
    return np.frombuffer(extra.tobytes(), dtype=np.intc)


@lru_cache(maxsize=1)
def _solver():
    solve = _library("fa3_sharing").midlayer_fa3_solve
    solve.restype = ctypes.c_int
    solve.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                      ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double))
    return solve


class _Time:
    """An index into the current task. Preserve individual float additions."""
    __slots__ = ("graph", "index")

    def __init__(self, graph, index):
        self.graph = graph
        self.index = index

    def __add__(self, value):
        return self.graph.append(self.index, -1, value)

    def __sub__(self, value):
        return self.graph.append(self.index, -1, -value)


class _Operand:
    """One live service in a launch-local schedule, even if two values coincide."""
    __slots__ = ("slot", "value")

    def __init__(self, slot, value):
        self.slot = slot
        self.value = value


class SharingSchedule:
    """Capture data dependencies of a straight-line copy/MMA/scalar schedule."""

    def __init__(self):
        self.edges = array("i")
        self.terms = array("d")
        self.pair = None
        self.operands = []
        self._expanded_indices = None

    def inputs(self, services):
        return tuple(_Operand(i, value) for i, value in enumerate(services))

    def _node(self, left, right, value):
        index = len(self.terms)
        if type(value) is _Operand:
            self.operands.append((index, value.slot))
            value = value.value
        self.edges.append(left)
        self.edges.append(right)
        self.terms.append(value)
        return index

    def append(self, left, right, value):
        return _Time(self, self._node(left, right, value))

    def index(self, value):
        if isinstance(value, _Time):
            if value.graph is not self:
                raise ValueError("SS/EX2 dependencies cannot cross tasks")
            return value.index
        return self._node(-1, -1, value)

    def latest(self, first, *others):
        result = self.index(first)
        for other in others:
            current = self.index(other)
            if result != current:
                result = self._node(result, current, 0.)
        return _Time(self, result)

    def earliest(self, first, second):
        # The first final-PV event replaces the empty minimum.
        if first == math.inf:
            return second
        return self.append(self.index(first), self.index(second), 1.)

    def scalar(self, start, service, index):
        return self.append(self.index(start), -2 - index, service)

    def _boundary(self, trace):
        return len(self.terms), 2 * len(trace["ss"]), len(trace["scalar"])

    def start_pair(self, state, trace, count):
        self.pair = self._boundary(trace), state, count

    def finish_pair(self, state, trace):
        begin, prior, count = self.pair
        carries = [(a.index, b.index) for a, b in zip(prior, state, strict=True) if a is not b]
        self.pair = begin, self._boundary(trace), carries, count

    def bind_pair(self, state, count):
        """Bind this task's uniform panel services, leaving entry clocks open."""
        outputs = tuple(self.index(v) for v in state)
        edges = tuple(self.edges)
        terms = tuple(self.terms[len(outputs):])
        # Use a fixed block so a growing KV span needs at most eight
        # instruction layouts for this dependency graph.
        blocks, tail = divmod(count, 8)
        block = _pair_instructions(edges, outputs, 8) if blocks else None
        remainder = _pair_instructions(edges, outputs, tail) if tail else None
        evaluate = _evaluator()

        def advance(entry):
            for _ in range(blocks):
                entry = evaluate(block, entry + terms, math.fsum)
            if remainder is not None:
                entry = evaluate(remainder, entry + terms, math.fsum)
            return entry
        return advance

    def _expand(self, intervals, phases, work, terms, count):
        """Relocate references to the previous pair, leaving invariant inputs alone."""
        import numpy as np
        (lo, ss0, s0), (hi, ss1, s1), carries, _ = self.pair
        stride = hi - lo
        repeats = index(count) - 1
        shift = stride * repeats
        if len(terms) + shift > (2**31 - 1) // 2:
            raise OverflowError("SS/EX2 schedule exceeds int32 workspace")
        if repeats < 0 or not all(a < lo <= b < hi for a, b in carries):
            raise ValueError("invalid SS/EX2 panel state")
        carries = tuple(carries)
        # Repeated pairs share their prefix for different panel counts.
        # Bound both the number and byte size of retained integer arrays.
        capacity = 1 << (repeats - 1).bit_length()

        def addresses(values, begin, end):
            data = np.asarray(values)
            body = data[begin:end]
            if not repeats or not len(body):
                extra = body[:0]
            elif capacity * body.nbytes <= 512 * 1024:
                extra = _repeated_indices(body.tobytes(), lo, stride, s1 - s0,
                                          carries, capacity)[:repeats * len(body)]
            else:
                extra = _repeated_indices.__wrapped__(body.tobytes(), lo, stride, s1 - s0,
                                                      carries, repeats)
            # The epilogue starts at the actual count, never at capacity.
            tail = data[end:]
            tail = tail + (tail >= lo) * np.int32(shift)
            tail -= (tail < -1) * np.int32(repeats * (s1 - s0))
            return np.concatenate((data[:end], extra, tail))

        def services(values, begin, end):
            result = values[:end]
            result.extend(values[begin:end] * repeats)
            result.extend(values[end:])
            return result

        # A bound launch-local program has fixed edges and scalar indices.
        # Adjacent tasks can share the relocated indices at the same count.
        # Always expand the current services, including both tails.
        previous = self._expanded_indices
        if previous is not None and previous[0] == count:
            _, edges, intervals, phases = previous
        else:
            edges = addresses(self.edges, 2*lo, 2*hi)
            intervals = addresses(intervals, ss0, ss1)
            phases = addresses(phases, s0, s1)
            if self.operands and edges.nbytes + intervals.nbytes + phases.nbytes <= 64 * 1024:
                self._expanded_indices = count, edges, intervals, phases
        return edges, services(terms, lo, hi), intervals, phases, services(work, s0, s1), shift

    def solve(self, result, trace, model, *, schedules=None, key=None):
        # One scalar index per original dependency, including zero work.
        intervals = array("i", (self.index(v) for interval in trace["ss"] for v in interval))
        phases = array("i", (self.index(start) for start, _ in trace["scalar"]))
        work = array("d", (work for _, work in trace["scalar"]))
        if not isinstance(result, _Time) or result.graph is not self:
            raise ValueError("invalid SS/EX2 schedule dimensions or result")
        last = result.index
        count = self.pair[3] if self.pair is not None else None
        answer = self._solve(last, intervals, phases, work, self.terms, count, model)
        # Bound the launch-local working set even with many distinct masks.
        # Larger programs and further layouts still solve in full.
        if schedules is not None and len(schedules) < 16 and len(self.terms) <= 4096:
            def replay(values, repeats, current):
                terms = self.terms[:]
                for address, slot in self.operands:
                    terms[address] = values[slot]
                return self._solve(last, intervals, phases, work, terms, repeats, current)

            schedules[key] = replay
        return answer

    def _solve(self, last, intervals, phases, work, terms, count, model):
        edges, shift = self.edges, 0
        if self.pair is not None:
            edges, terms, intervals, phases, work, shift = self._expand(
                intervals, phases, work, terms, count)
        if (len(edges) != 2 * len(terms) or len(intervals) % 2 or len(phases) != len(work)
                or not 0 < len(terms) <= (2**31 - 1) // 2
                or len(intervals) > 2 * len(terms) or len(phases) > len(terms)):
            raise ValueError("invalid SS/EX2 schedule dimensions or result")
        inputs = []
        for values, kind in zip((edges, terms, intervals, phases, work), "idiid", strict=True):
            view = memoryview(values)
            ctype = ctypes.c_int if kind == "i" else ctypes.c_double
            if (view.ndim != 1 or not view.c_contiguous or view.format != kind
                    or not len(view) or view.itemsize != ctypes.sizeof(ctype)):
                raise ValueError("invalid SS/EX2 workspace layout")
            inputs.append(ctypes.addressof(ctype.from_buffer(view)))
        answer = ctypes.c_double()
        status = _solver()(len(edges) // 2, len(intervals) // 2, len(phases), last + shift,
            *inputs, model["loss_fraction"], model["cycle_s"], ctypes.byref(answer))
        if status == 1:
            raise NotImplementedError("SS/EX2 source schedule did not converge")
        if status != 0:
            raise RuntimeError(f"invalid SS/EX2 schedule or workspace: {status}")
        return answer.value
