"""Exact partial evaluation of a private DAG with ordered ISLs.

A path costs a constant number of ticks plus an integer count of each
variable service. At a join retain the upper envelope of predecessor paths.
ISL slots are independent variables until the live frame has priced them.
"""
from dataclasses import dataclass


def _merge(bank, term):
    # Services are nonnegative. Only paths with componentwise dominance
    # can be discarded, even when the current and next critical paths differ.
    if term in bank:
        return
    for other in bank:
        if all(x >= y for x, y in zip(other, term)):
            return
    bank[:] = [other for other in bank if not all(x >= y for x, y in zip(term, other))]
    bank.append(term)


def transfer_aliases(dag, nlocal):
    """Repeated physical calls retain their DAG nodes and causal order.

    Only the call-ID suffix is dropped. Every remaining descriptor field,
    including ranks, payload, hardware and collective operation, must match.
    Check the actual bound services again on each new frame before use.
    """
    if dag is None or not dag.tape or len(dag.transfers) <= 32:
        return ()
    seen, pairs = {}, []
    for slot, call in enumerate(dag.transfers, nlocal):
        if not isinstance(call, tuple) or len(call) != 7 or call[5] is None:
            return ()
        try:
            first = seen.setdefault(call[1:], slot)
        except TypeError:
            return ()
        if slot != first:
            pairs.append((slot, first))
    return tuple(pairs)


def matches_transfers(recipe, aliases):
    if not aliases or getattr(recipe, "_wire_aliases", None) is aliases:
        return True
    if any(slot not in recipe.remote or ref not in recipe.remote
           or recipe.remote[slot] != recipe.remote[ref] for slot, ref in aliases):
        return False
    recipe._wire_aliases = aliases
    return True


def paths(graph, fixed, aliases=()):
    """Return sparse (constant, variable indices, ISLs) or decline expansion."""
    representatives = dict(aliases)
    slots = tuple(i for i, v in enumerate(fixed) if v is None and i not in representatives)
    if len(slots) > 48 or any(v is not None and v < 0 for v in fixed):
        return None
    index = {slot: i + 1 for i, slot in enumerate(slots)}
    roots = (0,) * (len(slots) + 1)
    pending = [[] for _ in graph.nodes]
    leaves = []
    work = 0
    for i, (slot, _, remote) in enumerate(graph.nodes):
        if slot >= len(fixed) or slot < 0:
            return None
        if remote and representatives:
            slot = representatives.get(slot, slot)
        variable = slot in index
        pos = index[slot] if variable else 0
        cost = 1 if variable else fixed[slot]
        children = graph.successors[i]
        for term in pending[i] or (roots,):
            updated = term[:pos] + (term[pos] + cost,) + term[pos+1:]
            if not children:
                _merge(leaves, updated)
                if len(leaves) > 16:
                    return None
            for j in children:
                if j <= i:
                    return None
                work += len(pending[j])
                if work > 100000 or len(pending[j]) >= 16:
                    return None
                _merge(pending[j], updated)
        pending[i] = None
    return tuple((term[0], tuple((k, n) for k, n in zip(slots, term[1:]) if n)) for term in leaves)


def routed_duration(terms, local, remote):
    """Price a branch envelope with the *current* ranked operator slots.

    The graph compiler proves that all cross-satellite transfers are
    ordered. Local services still depend on this step's histogram and KV.
    Terms contain integer multiplicities only, with no selected critical
    path, route or service cost from a different step.
    """
    split = len(local)
    best = 0
    for constant, slots in terms:
        duration = constant
        for slot, count in slots:
            value = local[slot] if slot < split else remote[slot]
            if value is None or value < 0:
                return None
            duration += value * count
        if duration > best:
            best = duration
    return best


@dataclass(frozen=True, slots=True)
class PathProgram:
    terms: tuple
    variables: tuple
    nlocal: int
    positions: tuple

    @classmethod
    def compile(cls, dag, durations, variables, aliases=()):
        if not dag or not dag.tape or not variables:
            return None
        if any(axis != ("history", 0) for _, _, _, _, axis, _ in variables):
            return None
        terms = paths(dag.graph, durations + (None,) * len(dag.transfers), aliases)
        if not terms:
            return None
        return cls.from_terms(terms, len(durations), variables)

    @classmethod
    def from_terms(cls, terms, nlocal, variables):
        compiled = []
        for _, curve, x, y, _, n in variables:
            dense = curve.clock_column(x)
            if dense is None:
                return None
            start, column = dense
            compiled.append((column, y-start, curve.grid[x], y, n))
        return cls(terms, tuple(compiled), nlocal, tuple(row[0] for row in variables))

    @classmethod
    def with_routes(cls, terms, nlocal, variables, sizes):
        """Fold only price slots determined by the current group sizes.

        A size is the *actual* (active experts, rows) for one rank group.
        Keep all remaining local histories, remote slots, and competing
        branches, even if this draw changes which branch is critical.
        """
        from astermind.engine.clock import ticks
        known, dynamic, counts = {}, [], {}
        for row in variables:
            slot, curve, _, _, axis, n = row
            if axis == ("history", 0):
                dynamic.append(row)
                continue
            if axis[0] == "history" or axis[1]:
                return None
            price, mode = curve.lookup(*sizes[axis[0]], total_only=True)
            if price is None:
                return None
            known[slot] = ticks(price)
            name = "offline_" + mode
            counts[name] = counts.get(name, 0) + n
        if not dynamic or not known:
            return None
        remaining = []
        for cost, branch in terms:
            unresolved = []
            for slot, count in branch:
                if slot in known:
                    cost += count * known[slot]
                else:
                    unresolved.append((slot, count))
            remaining.append((cost, tuple(unresolved)))
        program = cls.from_terms(tuple(remaining), nlocal, dynamic)
        if program is not None:
            return program, counts
        return None

    def bind(self, remote):
        # Bind once per current CellISL recipe. No duration survives a frame.
        indices = {slot: i for i, slot in enumerate(self.positions)}
        result = []
        for base, term in self.terms:
            operands = []
            for slot, count in term:
                if slot < self.nlocal:
                    operands.append((indices[slot], count))
                else:
                    base += remote[slot] * count
            result.append((base, tuple(operands)))
        return tuple(result)

    def evaluate(self, recipe, history):
        if getattr(recipe, "_path_program", None) is not self:
            recipe._path_terms = self.bind(recipe.remote)
            recipe._path_program = self
        return self.price(recipe._path_terms, history)

    def price(self, terms, history):
        values = []
        points = linear = 0
        for column, shift, exact, y, n in self.variables:
            i = history + shift
            if i < 0 or i >= len(column):
                return None
            value = column[i]
            if value < 0:
                return None
            values.append(value)
            if history + y in exact:
                points += n
            else:
                linear += n
        best = 0
        for base, operands in terms:
            end = base
            for i, count in operands:
                end += values[i] * count
            if end > best:
                best = end
        return best, points, linear

    def split(self):
        """Factor out ISL costs only if *every* remaining path uses them equally."""
        edges = {tuple((i, n) for i, n in term if i >= self.nlocal)
                 for _, term in self.terms}
        if len(edges) != 1:
            return None
        wire = edges.pop()
        return self.bind(dict.fromkeys((i for i, _ in wire), 0)), wire


def compute_columns(select, max_history):
    """Compile only local work, indexed by the exact integer history.

    Includes selectors, interpolation and clock rounding. Holds no transfer
    time, measured batch result, route, frame ID, request or mutable state.
    Different ISL coefficients need a new maximum in each frame and stay
    on the ordinary program. The cap bounds memory per distinct placement.
    """
    if type(max_history) is not int or max_history <= 0:
        return ()
    result = [None] * min(max_history, 65536)
    seen = {}
    for history in range(1, len(result)):
        graph = select(history)
        if graph is None:
            continue
        identity = id(graph)
        program = graph.path_program
        if identity not in seen:
            seen[identity] = program.split()
        pair = seen[identity]
        if pair:
            terms, wire = pair
            price = program.price(terms, history)
            if price is not None:
                result[history] = (identity, graph, wire, *price)
    return tuple(result) if any(result) else ()
