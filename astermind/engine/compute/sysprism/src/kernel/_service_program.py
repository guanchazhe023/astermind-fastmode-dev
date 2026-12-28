"""Arithmetic plans for repeated, unpriced kernel work.

A plan is specialized to one validated native work record and its hardware
configuration. Only raw demand and specification fields can be operands.
The numerical solver executes every operation and comparison again, with
fresh slots for every call. Launch bounds and external memory stay live.
"""

from array import array
from contextvars import ContextVar
from copy import copy
import ctypes
from functools import lru_cache
import math
import sys
import operator
from types import CodeType, FunctionType, MappingProxyType

from astermind.engine.compute.sysprism.src.kernel._numeric import _library
from astermind.engine.compute.sysprism.src.kernel.prediction_cache import (
    PredictionPreparation,
    _bind_pipeline_checks,
    _current_plan_storage,
    prediction_cache_scope,
    runtime_lru_cache,
)


@lru_cache(maxsize=1)
def _evaluator():
    solve = _library("service_ops", python_api=True).midlayer_evaluate_services
    solve.argtypes = (ctypes.py_object, ctypes.py_object, ctypes.py_object)
    solve.restype = ctypes.py_object
    return solve


@lru_cache(maxsize=1)
def _diagnostic_binder():
    bind = _library("service_ops", python_api=True).midlayer_bind_diagnostics
    bind.argtypes = (ctypes.py_object,) * 4
    bind.restype = ctypes.py_object
    return bind


class _NotStraightLine(Exception):
    """The general resource model owns this operation."""


_BUILDING = ContextVar("service_program_builder", default=None)
_SEQUENCE_LAYOUTS = ContextVar("service_sequence_layouts", default=None)
_ADD, _SUB, _MUL, _DIV, _MAX, _SUM, _NEXT, _ULP, _LT, _LE, _GT, _GE, _EQ, _NE = range(14)
_INVERSE = {_LT: _GE, _GT: _LE, _LE: _GT, _GE: _LT, _EQ: _NE, _NE: _EQ}


def _binary(op, function, reverse=False):
    def apply(self, other):
        if not isinstance(other, (int, float)):
            return NotImplemented
        left, right = (other, self) if reverse else (self, other)
        value = function(float(left), float(right))
        if type(value) is bool:
            self.graph.emit(op if value else _INVERSE[op], left, right)
            return value
        return self.graph.binary(value, op, left, right)
    return apply


class _Scalar(float):
    """A numeric value and its producer, confined to one lowering pass."""

    __slots__ = ("graph", "index")

    def __new__(cls, value, graph, index):
        result = float.__new__(cls, value)
        result.graph, result.index = graph, index
        return result

    __hash__ = float.__hash__
    __add__ = _binary(_ADD, operator.add)
    __radd__ = _binary(_ADD, operator.add, True)
    __sub__ = _binary(_SUB, operator.sub)
    __rsub__ = _binary(_SUB, operator.sub, True)
    __mul__ = _binary(_MUL, operator.mul)
    __rmul__ = _binary(_MUL, operator.mul, True)
    __truediv__ = _binary(_DIV, operator.truediv)
    __rtruediv__ = _binary(_DIV, operator.truediv, True)
    __lt__ = _binary(_LT, operator.lt)
    __le__ = _binary(_LE, operator.le)
    __gt__ = _binary(_GT, operator.gt)
    __ge__ = _binary(_GE, operator.ge)
    __eq__ = _binary(_EQ, operator.eq)
    __ne__ = _binary(_NE, operator.ne)


def service_sum(items):
    graph = _BUILDING.get()
    if graph is None:
        return math.fsum(items)
    terms = tuple(items)
    if not terms:
        return 0.
    total = math.fsum(terms)
    index = graph.reserve()
    graph.code.extend((_SUM, len(terms), 0))
    graph.code.extend(graph.index(term) for term in terms)
    return _Scalar(total, graph, index)


def unit_fraction(value, active, total):
    """Keep occupancy a ratio of counts, even in a lowered expression."""
    if type(value) is _Scalar:
        return value * (value.graph.input(active) / total)
    return value * (active / total)


def previous_rate(value):
    result = math.nextafter(value, 0.)
    if type(value) is _Scalar:
        return value.graph.binary(result, _NEXT, value, 0)
    return result


def rate_ulp(value):
    result = math.ulp(value)
    if type(value) is _Scalar:
        return value.graph.binary(result, _ULP, value, 0)
    return result


def lowering_services():
    return _BUILDING.get() is not None


def selected_access_service(service):
    """Label the matched hardware record only after exact signature lookup."""
    graph = _BUILDING.get()
    return service if graph is None else graph.mark(service)


def lower_chain(code, operations, values, result):
    """Rebase the checked max-plus instructions on this graph's operands.

    The ordinary sequence evaluator computed the current endpoints. We need
    a labelled scalar only for each endpoint, not each matrix coefficient.
    """
    graph = _BUILDING.get()
    slots = list(map(graph.index, values))
    code = memoryview(code).cast("i")
    for i in range(0, 2 * operations, 2):
        a, b = code[i], code[i + 1]
        key = (_MAX, slots[~a], slots[b]) if a < 0 else (_ADD, slots[a], slots[b])
        slots.append(graph.producer(key))
    return [_Scalar(value, graph, slots[k]) if k >= 0 else -math.inf
            for value, k in zip(result, code[2 * operations:], strict=True)]


class _Graph:
    def __init__(self):
        self.inputs = []
        self.literals = {}
        # Append references while interning expressions, then pack the complete
        # instruction stream in one pass when the graph is accepted.
        self.code = [0]
        self.count = 0
        self.copies = {}
        self.producers = {}

    def input(self, value):
        # Integer counts and unit literals only. Work and hardware use field
        # references, so no floating observation becomes a numeric constant.
        if len(self.inputs) >= 16384:
            raise _NotStraightLine
        self.inputs.append(float(value))
        return _Scalar(value, self, -len(self.inputs))

    def index(self, value):
        if type(value) is _Scalar and value.graph is self:
            if type(value.index) is tuple:
                if len(self.inputs) >= 16384:
                    raise _NotStraightLine
                self.inputs.append(value.index)
                value.index = -len(self.inputs)
            return value.index
        # A float that merely equals a model constant is not a literal.
        # Unsupported numerical transforms terminate lowering here.
        if (type(value) is int and abs(value) <= 2**53
                or type(value) is float and (not value or math.isinf(value)
                                             or id(value) in _source_literals())):
            signed = (value, math.copysign(1., value))
            if signed not in self.literals:
                self.literals[signed] = self.input(value).index
            return self.literals[signed]
        raise _NotStraightLine

    def reserve(self):
        if self.count >= 16384:
            raise _NotStraightLine
        self.count += 1
        return self.count - 1

    def emit(self, op, left, right):
        return self.producer((op, self.index(left), self.index(right)))

    def producer(self, key):
        # The same register or matrix expression occurs in many task
        # endpoints. Only identical ordered operands have one producer.
        if key in self.producers:
            return self.producers[key]
        index = self.reserve()
        self.producers[key] = index
        self.code.extend(key)
        return index

    def binary(self, value, op, left, right):
        return _Scalar(value, self, self.emit(op, left, right))

    def mark(self, value, origin=None):
        """Label only private source records, never a solved diagnostic."""
        kind = type(value)
        if kind is float:
            if origin is None:
                raise _NotStraightLine
            return _Scalar(value, self, origin)
        if kind in (str, int, bool, type(None)):
            return value
        if id(value) in self.copies:
            return self.copies[id(value)]
        if kind in (tuple, list):
            marked = kind(self.mark(v, (value, i)) for i, v in enumerate(value))
        elif kind in (dict, MappingProxyType):
            marked = kind({k: self.mark(v, (value, k)) for k, v in value.items()})
        elif kind.__module__ in ("astermind.engine.compute.sysprism.src.kernel.model_contract", "astermind.engine.compute.sysprism.src.kernel.formula"):
            marked = object.__new__(kind)
            fields = vars(value)
            vars(marked).update((k, self.mark(v, (fields, k))) for k, v in fields.items())
        else:
            raise _NotStraightLine
        self.copies[id(value)] = marked
        return marked

    def hardware(self, hw):
        """Use raw rates and mechanism inputs from the verified HWSpec only."""
        target = copy(hw)
        target.resources = tuple(copy(resource) for resource in hw.resources)
        for resource, original in zip(target.resources, hw.resources, strict=True):
            for name in ("_capacity_per_unit_per_clk", "_capacity_per_clk",
                         "_nominal_clock_hz", "service_rates_per_unit_s",
                         "active_unit_service_time_s", "service_setup_time_s",
                         "exact_request_services"):
                if name in vars(resource):
                    setattr(resource, name, self.mark(vars(original)[name], (vars(original), name)))
            # Interpolation coordinates are integer counts. Label them too,
            # so the fraction is derived from counts and never from a price.
            if resource.active_unit_service_time_s:
                for model in resource.active_unit_service_time_s.values():
                    points = model["active_units"]
                    if any(type(n) is not int or abs(n) > 2**53 for n in points):
                        raise _NotStraightLine
                    model["active_units"] = tuple(self.input(n) for n in points)
        target._role_map = {r.role: r for r in target.resources}
        target._res_map = {r.name: r for r in target.resources}
        # Keep the complete access-class index for validation and selection.
        # Only selected_access_service needs operands from its capacity table.
        for name in ("l2_latency_ns", "dram_latency_ns", "dram_read_capacity_per_clk",
                     "dram_write_capacity_per_clk",
                     "memory_dependency_task_latency_model", "launch_latency_model"):
            if name in vars(hw):
                setattr(target, name, self.mark(vars(hw)[name], (vars(hw), name)))
        # A clock support threshold selects a valid configuration. It is
        # never a numerical operand of the service equation.
        if target.memory_dependency_task_latency_model is not None:
            key = "maximum_sm_clock_hz"
            target.memory_dependency_task_latency_model[key] = hw.memory_dependency_task_latency_model[key]
        return target

    def encode(self, result):
        """Keep record layouts, static labels and output indices, never times."""
        from astermind.engine.compute.sysprism.src.kernel.model_contract import MemoryNodeDiagnostic, PipelineDiagnostics, _WorkerTaskOrder
        outputs, constants, records, seen = {}, [], [], {}

        def visit(item):
            kind = type(item)
            if kind is _Scalar or kind is float:
                if kind is float and item != 0.:
                    raise _NotStraightLine
                key = self.index(item)
                if key not in outputs:
                    outputs[key] = len(outputs)
                return 0, outputs[key]
            if kind is _WorkerTaskOrder:
                # Store only immutable assignment labels. All of the leader
                # times below remain ordinary outputs of this invocation.
                if type(item.rows) is not tuple or any(
                        type(row) is not tuple or len(row) != 3 or type(row[0]) is not int
                        or type(row[1]) is not str or type(row[2]) is not int for row in item.rows):
                    raise _NotStraightLine
            if kind in (int, str, bool, type(None), _WorkerTaskOrder) or kind is tuple and not item:
                constants.append(item)
                return 1, len(constants) - 1
            if id(item) in seen:
                return 2, seen[id(item)]
            if kind is tuple:
                names, values = (), item
            elif kind in (dict, MappingProxyType):
                names, values = tuple(item), item.values()
            elif kind is PipelineDiagnostics:
                fields = object.__getattribute__(item, "__dict__")
                names, values = tuple(fields), fields.values()
            elif kind.__module__ == "astermind.engine.compute.sysprism.src.kernel.model_contract":
                names, values = tuple(vars(item)), vars(item).values()
            else:
                raise _NotStraightLine
            if kind is MemoryNodeDiagnostic and item.saturated and type(item.rho) is float:
                # Saturation is a branch reporting exactly unit utilization.
                if item.rho != 1.:
                    raise _NotStraightLine
                values = (self.input(1) if name == "rho" else v
                          for name, v in vars(item).items())
            parts = tuple(map(visit, values))
            seen[id(item)] = len(records)
            records.append((kind, names, parts))
            return 2, len(records) - 1

        try:
            visit(result)
        finally:
            # The recursive closure otherwise retains the whole builder and
            # its producer table until cyclic collection resumes in Serving.
            del visit
        bases = 0, len(outputs), len(outputs) + len(constants)
        layout = []
        for kind, names, parts in records:
            indices = tuple(bases[block] + index for block, index in parts)
            layout.append((kind, names, indices))

        self.code[0] = len(self.inputs) + self.count
        self.code.extend(outputs)
        instructions = array("i", self.code).tobytes()
        return _Program(instructions, tuple(reversed(self.inputs)), tuple(constants), tuple(layout))


class _Program:
    __slots__ = ("instructions", "inputs", "constants", "layout")

    def __init__(self, instructions, inputs, constants, layout):
        self.instructions = instructions
        self.inputs = inputs
        self.constants = constants
        self.layout = layout

    def solve(self):
        outputs = _evaluator()(self.instructions, self.inputs, math.fsum)
        return _diagnostic_binder()(outputs, self.constants, self.layout, object.__new__)


def bind_private_input(inp, hardware, source, checks):
    """Only a verified repeated, native work-table hit can supply a program."""
    current = _current_plan_storage()
    current[bind_private_input] = inp, hardware, source, checks
    return inp


def _compatible(inp, source):
    # Other per-call annotations, such as GEMM's finite stream startup,
    # are applied by _finish_prediction after this solve.
    # _private_work copies the flat dictionary but shares each scalar.
    # Identity distinguishes bool/int/float, signed zero and replaced fields.
    if (type(inp) is not type(source) or type(inp.demand_per_resource) is not dict
            or inp.resource_time_overrides_ns or inp.global_store_completion_ns is not None
            or len(inp.demand_per_resource) != len(source.demand_per_resource)):
        return False
    for (key, value), (original_key, original_value) in zip(
            inp.demand_per_resource.items(), source.demand_per_resource.items()):
        if key is not original_key or value is not original_value:
            return False
    return (inp.active_units is source.active_units and inp.mem_model is source.mem_model
            and inp.grid_size is source.grid_size and inp.block_size is source.block_size
            and inp.launch_grid is source.launch_grid and inp.launch_block is source.launch_block
            and inp.launch_task_kind is source.launch_task_kind
            and inp.dram_capacity_multiplier is source.dram_capacity_multiplier
            and inp.sm_freq_hz is source.sm_freq_hz and inp.dram_freq_hz is source.dram_freq_hz
            and inp.pipeline_plan is source.pipeline_plan
            and inp.competing_pipeline_floor is source.competing_pipeline_floor
            and inp.memory_paths is source.memory_paths and inp.compute_demands is source.compute_demands
            and inp.dependency_paths is source.dependency_paths)


@runtime_lru_cache(maxsize=1, structural=True)
def _lowering_preparation():
    # Keep the larger lowering-only sequence programs separate from the
    # ordinary solver's smaller programs. Each graph still has a fresh scope
    # for all numeric caches, including matrix powers and stage diagnostics.
    return PredictionPreparation()


def _compile(formula, source):
    from astermind.engine.compute.sysprism.src.kernel.model_contract import PipelineWorkPlan
    if source.pipeline_plan is not None and type(source.pipeline_plan) is not PipelineWorkPlan:
        return None
    graph = _Graph()
    token = _BUILDING.set(graph)
    try:
        with prediction_cache_scope(preparation=_lowering_preparation()):
            work = graph.mark(source)
            _bind_pipeline_checks(work, {})
            evaluator = type(formula)(graph.hardware(formula.hw))
            raw = evaluator._solve_resources(work)
            return graph.encode(raw)
    except _NotStraightLine:
        return None
    finally:
        graph.copies.clear()
        _BUILDING.reset(token)


@lru_cache(maxsize=1)
def _source_literals():
    """Retain the actual code constants to distinguish equal-valued results."""
    from astermind.engine.compute.sysprism.src.kernel import formula, memory_path_solver, pipeline_model
    numbers = {}

    def record(code):
        for element in code.co_consts:
            if type(element) is CodeType:
                record(element)
            elif type(element) is float and element in (1., -1., 2., 8., 1e-9, 1e-12):
                numbers[id(element)] = element

    for owner in (formula.PerformanceFormula, memory_path_solver, pipeline_model):
        for member in vars(owner).values():
            if type(member) is FunctionType:
                record(member.__code__)
    return numbers


def native_sources(formula_type):
    """Capture solver bindings once, before the first user invocation.

    Check the methods, imported aliases and code objects once per physical
    plan. A replaced solver must execute directly, even if it is installed
    after warmup and the work and hardware objects have not changed.
    """
    from astermind.engine.compute.sysprism.src.kernel import memory_path_solver, pipeline_model
    from astermind.engine.compute.sysprism.src.kernel.hardware_spec import HWSpec, Resource

    owners = (formula_type, sys.modules[formula_type.__module__], HWSpec, Resource,
              memory_path_solver, pipeline_model, pipeline_model._WorkerLayout,
              pipeline_model.PipelineTaskDiagnostic, pipeline_model.PipelineDiagnostics)
    bindings = []
    for owner in owners:
        namespace = vars(owner)
        for name, item in namespace.items():
            function = item.__func__ if type(item) in (staticmethod, classmethod) else item
            if type(function) is FunctionType:
                bindings.append((namespace, name, item, function, function.__code__))

    def unchanged():
        return all(name in namespace and namespace[name] is original and fn.__code__ is code
                   for namespace, name, original, fn, code in bindings)

    return formula_type, unchanged


def evaluate_resources(formula, inp, sources):
    current = _current_plan_storage()
    if current is None or bind_private_input not in current:
        return formula._solve_resources(inp)
    private, hardware, source, checks = current[bind_private_input]
    if private is not inp or hardware is not formula.hw or not _compatible(inp, source):
        return formula._solve_resources(inp)
    expected_type, unchanged = sources
    if type(formula) is not expected_type or len(vars(formula)) != 1:
        return formula._solve_resources(inp)
    if unchanged not in current:
        current[unchanged] = unchanged()
    if not current[unchanged]:
        return formula._solve_resources(inp)
    if _compile not in checks:
        checks[_compile] = 0
    program = checks[_compile]
    if type(program) is int:
        if program < 24:
            checks[_compile] = program + 1
        else:
            # The two passes have isolated numerical workspaces. Hand only
            # immutable sequence instructions from this solve to its compiler.
            layouts = {}
            token = _SEQUENCE_LAYOUTS.set(layouts)
            try:
                ordinary = formula._solve_resources(inp)
                program = _compile(formula, source)
            finally:
                _SEQUENCE_LAYOUTS.reset(token)
                layouts.clear()
            if program is not None and program.solve() != ordinary:
                raise RuntimeError("inconsistent native service arithmetic")
            checks[_compile] = program
            return ordinary
    elif program is not None:
        return program.solve()
    return formula._solve_resources(inp)
