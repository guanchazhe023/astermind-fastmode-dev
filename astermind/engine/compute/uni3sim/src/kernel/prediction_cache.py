"""Runtime work caches owned by one prediction experiment.

Code, schema and configuration loaders do not belong in this scope. Entries
are created lazily so predictors imported after experiment entry participate.
"""

from collections import OrderedDict
from collections.abc import MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
from gc import get_referents
from io import BytesIO
import pickle
from time import perf_counter
from types import MappingProxyType


_RUNTIME_CACHES = ContextVar("kernel_runtime_caches", default=None)
_PUBLIC_INPUT_OBSERVER = ContextVar("kernel_public_input_observer", default=None)
_PUBLIC_INPUT_PRODUCER = ContextVar("kernel_public_input_producer", default=None)


def public_resource_input_observation_active():
    """Whether a recording caller needs a complete public resource input."""
    return _PUBLIC_INPUT_OBSERVER.get() is not None


@contextmanager
def _observe_public_resource_inputs(observer):
    """Observe current successful Forward inputs within one recording run.

    This is a private recording hook, not an input/result memo. The observer
    receives ``(kernel, hardware, value, *, capture_wall_s)`` synchronously,
    before Forward returns. The capture time must be included once alongside
    the observer's own projection cost in recording metadata; the full
    operation remains inside simulation timing.
    It must consume that current invocation's evidence without mutating the
    source input or hardware. No tuple or hardware is retained by this scope.
    """
    if not callable(observer):
        raise TypeError("public resource input observer must be callable")
    registration = (observer, object())
    token = _PUBLIC_INPUT_OBSERVER.set(registration)
    try:
        yield
    finally:
        _PUBLIC_INPUT_OBSERVER.reset(token)


@contextmanager
def _public_resource_input_producer(kernel, hardware, method):
    registration = _PUBLIC_INPUT_OBSERVER.get()
    if registration is None:
        yield
        return
    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelSpec
    eligible = (type(kernel) is KernelSpec and type(hardware) is HWSpec
        and kernel.kind in (KernelType.FLASH_ATTN, KernelType.FUSED_MOE)
        and method in ("two_step", "operator_roofline", "roofline_span_floor"))
    pending = []
    producer = (registration, kernel, hardware, pending) if eligible else None
    token = _PUBLIC_INPUT_PRODUCER.set(producer)
    try:
        yield
    except BaseException:
        raise
    else:
        # Delivery happens only after successful prediction. Reset first so
        # an observer's own resource export cannot recursively publish itself.
        _PUBLIC_INPUT_PRODUCER.reset(token)
        token = None
        if producer is not None and _PUBLIC_INPUT_OBSERVER.get() is registration:
            observer_token = _PUBLIC_INPUT_PRODUCER.set(None)
            try:
                for value, capture_wall_s in pending:
                    registration[0](kernel, hardware, value,
                                    capture_wall_s=capture_wall_s)
            finally:
                _PUBLIC_INPUT_PRODUCER.reset(observer_token)
    finally:
        pending.clear()
        if token is not None:
            _PUBLIC_INPUT_PRODUCER.reset(token)


def _retain_public_resource_input(kernel, hardware, value):
    """Keep only an actual implicit-default public input for this Forward."""
    producer = _PUBLIC_INPUT_PRODUCER.get()
    if (producer is None or producer[0] is not _PUBLIC_INPUT_OBSERVER.get()
            or producer[1] is not kernel or producer[2] is not hardware):
        return value
    started = perf_counter()
    from dataclasses import replace
    import math
    if _implicit_input_kernel() is not kernel:
        return value
    from astermind.engine.compute.uni3sim.src.kernel.model_contract import PredictionInput
    if (type(value) is not tuple or len(value) != 2
            or type(value[0]) is not PredictionInput):
        raise TypeError("public resource observer requires the complete canonical input tuple")
    if (type(value[1]) not in (int, float) or not math.isfinite(value[1])
            or value[1] < 0):
        raise ValueError("public resource observer requires finite nonnegative compulsory bytes")
    # Canonical construction validates and copies both mutable outer mappings.
    # The remaining public fields are immutable source-contract records.
    snapshot = (replace(value[0]), value[1])
    producer[3].append((snapshot, perf_counter() - started))
    return value


_WORK_TABLE = object()


class _PreparedWork(OrderedDict):
    """One bounded LRU for a hardware snapshot's duration-free builders.

    Static operator recipes share space with changing layouts, collectives
    and routing. Keep recent recipes through bursts of distinct submissions.
    """
    capacity = 1024

    def remember(self, key, value):
        self[key] = value
        self.move_to_end(key)
        if len(self) > self.capacity:
            self.popitem(last=False)


def _mapping_input(mapping):
    return _mapping_input, (dict(mapping),)


def _serialize_source(value):
    """Exact local keys only. No deserialization or global reducer changes."""
    buffer = BytesIO()
    encoder = pickle.Pickler(buffer, protocol=5)
    encoder.dispatch_table = {MappingProxyType: _mapping_input}
    encoder.dump(value)
    return buffer.getvalue()


def source_snapshot(value):
    """Reuse bytes only for an unchanged native input within its preparation.

    The second plan using an object builds an identity proof. One-off
    shapes pay only serialization even with several same-plan consumers.
    Keep equal submissions under the same byte key. Rebuild the snapshot
    whenever a field or backing mapping changes.
    """
    scope = _RUNTIME_CACHES.get()
    if scope is None or scope[0] is scope[1] or public_resource_input_observation_active():
        return _serialize_source(value)
    _, kernel_spec, _ = _prediction_modules()
    if type(value) is not kernel_spec.KernelSpec:
        return _serialize_source(value)
    prepared = scope[1]
    if source_snapshot not in prepared:
        prepared[source_snapshot] = OrderedDict()
    table = prepared[source_snapshot]
    key = id(value)
    # Keep no reference to the plan or its predictions in the preparation.
    current = scope[0]
    if source_snapshot not in current:
        current[source_snapshot] = object()
    token = current[source_snapshot]
    if key in table:
        original, records, snapshot, first_plan = table[key]
        if original is not value:
            raise RuntimeError("source snapshot identity collision")
        table.move_to_end(key)
        if records is not None and _config_matcher()(records):
            return snapshot
        if records is not None or token is not first_plan:
            records = _kernel_records(value)
    else:
        records = None
        if len(table) >= 512:
            table.popitem(last=False)
    snapshot = _serialize_source(value)
    table[key] = value, records, snapshot, token
    return snapshot


@lru_cache(maxsize=1)
def _prediction_modules():
    # The memory builders import this module for runtime_lru_cache.
    from astermind.engine.compute.uni3sim.src.kernel import hardware_spec, kernel_spec, memory_access_builder
    return hardware_spec, kernel_spec, memory_access_builder


def _analytical_plan(kernel, hardware):
    """Return only a state-free native invocation with plan-owned preparation."""
    scope = _RUNTIME_CACHES.get()
    if scope is None or scope[0] is scope[1] or public_resource_input_observation_active():
        return None
    hardware_spec, kernel_spec, builder = _prediction_modules()
    if (type(hardware) is hardware_spec.HWSpec and type(kernel) is kernel_spec.KernelSpec
            and builder.implicit_prediction_source(kernel)):
        return scope
    return None


def current_stage_predictions(kernel, hardware, method):
    """Equivalent child calls share only in this synchronous physical plan."""
    from astermind.engine.compute.uni3sim.src.kernel.cache_state import active_cache
    # A price alone cannot replay a child submission's reads or writes. Let
    # the enclosing call own its complete trace, including all expert ranks.
    if active_cache() is not None:
        return None
    scope = _analytical_plan(kernel, hardware)
    if scope is None:
        return None
    current, _ = scope
    identity = (current_stage_predictions, id(hardware), method)
    if identity not in current:
        current[identity] = hardware, {}
    return current[identity][1]


# Use the checker only once prediction has loaded its native config checks.
# Constructing a standalone diagnostic must never initiate a native build.
_normalized_prediction_fields = None
_partition_rows = None


@lru_cache(maxsize=1)
def _config_matcher():
    global _normalized_prediction_fields, _partition_rows
    import ctypes
    from astermind.engine.compute.uni3sim.src.kernel._numeric import _library
    library = _library("config_state", python_api=True)
    matches = library.midlayer_config_checker
    matches.argtypes = (ctypes.py_object,)
    matches.restype = ctypes.py_object
    checker = library.midlayer_prediction_checker
    checker.argtypes = (ctypes.py_object,)
    checker.restype = ctypes.py_object
    check_records = matches(library)
    _normalized_prediction_fields = checker(library)
    partition = library.midlayer_partition_rows
    partition.argtypes = (ctypes.py_object,)
    partition.restype = ctypes.py_object
    _partition_rows = partition(library)
    return check_records


def _config_records(hardware):
    from astermind.engine.compute.uni3sim.src.kernel.hardware_spec import HWSpec, Resource, ResourceGroup
    from astermind.engine.compute.uni3sim.src.kernel.model_contract import MemoryAccessClassService, MemoryAccessClassSignature

    return _identity_records(hardware, (HWSpec, Resource, ResourceGroup,
                                      MemoryAccessClassService, MemoryAccessClassSignature))


def _kernel_records(kernel):
    from astermind.engine.compute.uni3sim.src.kernel.kernel_backend import KernelRequest
    from astermind.engine.compute.uni3sim.src.kernel.kernel_spec import KernelType, KernelSpec, L2ExecutionContext, PhysicalTransferConfig
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_config import LaunchConfig
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.launch_program import (
        BlockStageProgram, CannGemmLaunchProgram, GpuCtaRasterProgram,
        IndexedRowsProgram, StripedCopyProgram, VectorCoreStageProgram,
    )
    from astermind.engine.compute.uni3sim.src.kernel.launch_config.tiling_spec import TilingSpec

    return _identity_records(kernel, (
        KernelRequest, KernelSpec, L2ExecutionContext, PhysicalTransferConfig, LaunchConfig, TilingSpec,
        BlockStageProgram, CannGemmLaunchProgram, GpuCtaRasterProgram,
        IndexedRowsProgram, StripedCopyProgram, VectorCoreStageProgram,
    ), enum=KernelType)


def _identity_records(root, native_types, *, enum=None):
    """Own both ends of all mutable edges in a native source, including cycles.

    Changing even one field to an equal value of a different type invalidates
    the proof. Immutable tuples may contain further mutable containers.
    Foreign objects keep the ordinary serialization and validation path.
    """
    records, pending, seen = [], [root], set()
    while pending:
        item = pending.pop()
        kind = type(item)
        if enum is not None and item is enum:
            continue  # KernelType.__objclass__ in a native member's dictionary
        if kind is not enum and type(kind) is not type:
            return None
        if kind in (str, int, float, bool, type(None), bytes) or id(item) in seen:
            continue
        seen.add(id(item))
        if kind is dict:
            keys, values = tuple(item), tuple(item.values())
            records.append((item, keys, values))
            pending.extend(keys)
            pending.extend(values)
        elif kind is tuple:
            # Launch labels, integer demands and row ownership masks have
            # no mutable edges when their elements are exact native scalars.
            for field in item:
                if type(field) is not str and type(field) is not int and type(field) is not bool:
                    pending.append(field)
        elif kind is list or kind is frozenset:
            if kind is list:
                records.append((item, None, tuple(item)))
            pending.extend(item)
        elif kind is MappingProxyType and enum is not None:
            # A read-only view can still wrap a mutable dictionary. Only
            # admit a single inspectable built-in dict, never a proxy over
            # a user-defined mapping with arbitrary iteration semantics.
            owners = get_referents(item)
            if len(owners) != 1 or type(owners[0]) is not dict:
                return None
            pending.append(owners[0])
        elif kind is enum or kind in native_types:
            records.append((item, kind, vars(item)))
            pending.append(vars(item))
        else:
            return None
    return tuple(records)


def prepared_work_key(kernel, hardware, builder, *, projection=None, replay=None):
    """One configuration snapshot per synchronous plan, bounded across plans.

    The owner changes the preparation on a source epoch change. A hardware
    object may be edited between plans, so object identity alone is unsafe.
    Only supported native configuration graphs can reuse this structure.
    """
    from astermind.engine.compute.uni3sim.src.kernel.cache_state import active_cache
    if active_cache() is not None and kernel.variant in ("gemm", "gemv"):
        if replay is None:
            return None
        builder = (builder, replay)
    scope = _analytical_plan(kernel, hardware)
    if scope is None:
        return None
    current, prepared = scope
    identity = (_WORK_TABLE, id(hardware))
    if identity not in current:
        if _WORK_TABLE not in prepared:
            prepared[_WORK_TABLE] = OrderedDict()
        targets = prepared[_WORK_TABLE]
        if identity not in targets or not _config_matcher()(targets[identity][1]):
            records = _config_records(hardware)
            if records is None:
                current[identity] = (hardware, None, None)
                return None
            targets[identity] = (hardware, records, _PreparedWork())
        targets.move_to_end(identity)
        if len(targets) > 8:
            targets.popitem(last=False)
        current[identity] = targets[identity]
    if current[identity][2] is None:
        return None
    # Only the work owner may declare that some fields have no bearing
    # on its physical resource demand. Never replace the actual input.
    if projection is not None:
        fields = projection(kernel)
        if fields is None:
            return None
        return current[identity][2], (builder, projection, source_snapshot(fields))
    return current[identity][2], (builder, source_snapshot(kernel))


def has_prediction_preparation():
    """Whether this plan has an explicit owner for reusable structure."""
    scope = _RUNTIME_CACHES.get()
    return scope is not None and scope[0] is not scope[1]


def _current_plan_storage():
    """Only the synchronous plan, never a shared preparation or implicit LRU."""
    scope = _RUNTIME_CACHES.get()
    return None if scope is None or scope[0] is scope[1] else scope[0]


def _bind_pipeline_checks(kernel_input, checks):
    """Bind the private validation records to their live immutable demand."""
    current, _ = _RUNTIME_CACHES.get()
    for plan in (kernel_input.pipeline_plan, kernel_input.competing_pipeline_floor):
        if plan is not None:
            current[(_bind_pipeline_checks, id(plan))] = (plan, kernel_input.compute_demands, checks)


def pipeline_checks(plan, compute_demands):
    scope = _RUNTIME_CACHES.get()
    key = _bind_pipeline_checks, id(plan)
    if scope is None or key not in scope[0]:
        return None
    source, demands, checks = scope[0][key]
    if source is plan and demands is compute_demands:
        return checks
    return None


def _implicit_input_kernel():
    """Only a private analytical invocation can own implicit source records."""
    from contextvars import copy_context
    from astermind.engine.compute.uni3sim.src.kernel.memory_access_builder import (
        _BindingInvocation, _PREDICTION_MEMORY_BINDINGS,
    )
    context = copy_context()
    if _PREDICTION_MEMORY_BINDINGS in context:
        invocation = context[_PREDICTION_MEMORY_BINDINGS]
        if type(invocation) is _BindingInvocation and invocation.implicit:
            return invocation.kernel
    return None


def _can_share_program_validation():
    """Avoid retaining caller-owned bindings and observation data across steps."""
    scope = _RUNTIME_CACHES.get()
    return (scope is not None and scope[0] is not scope[1]
            and not public_resource_input_observation_active()
            and _implicit_input_kernel() is not None)


class PredictionPreparation:
    """Owner of bounded, explicitly duration-free builders across plans."""

    def __init__(self):
        self._caches = {}


@contextmanager
def prediction_cache_scope(*, reuse=False, preparation=None):
    """Start an isolated run, or join an explicitly active enclosing run.

    A fresh plan may inherit only structural builders. All other caches,
    including transition powers, work diagnostics and caller bindings, are
    released even when pricing exits with an exception.
    """
    if reuse and preparation is not None:
        raise ValueError("joining a prediction scope cannot change its owner")
    if preparation is not None and type(preparation) is not PredictionPreparation:
        raise TypeError("prediction preparation must be PredictionPreparation")
    if reuse and _RUNTIME_CACHES.get() is not None:
        yield
        return
    caches = {}
    structures = caches if preparation is None else preparation._caches
    token = _RUNTIME_CACHES.set((caches, structures))
    try:
        yield
    finally:
        _RUNTIME_CACHES.reset(token)
        caches.clear()


def runtime_lru_cache(maxsize=128, typed=False, *, structural=False):
    """Keep functools' key semantics and capacity within each run."""
    def decorate(builder):
        identity = object()
        factory = lambda: lru_cache(maxsize=maxsize, typed=typed)(builder)
        default = factory()

        def current():
            scope = _RUNTIME_CACHES.get()
            if scope is None:
                return default
            caches = scope[1] if structural else scope[0]
            if identity not in caches:
                caches[identity] = factory()
            return caches[identity]

        @wraps(builder)
        def cached(*args, **kwargs):
            return current()(*args, **kwargs)

        cached.cache_info = lambda: current().cache_info()
        cached.cache_clear = lambda: current().cache_clear()
        cached.cache_parameters = default.cache_parameters
        return cached
    return decorate


class RuntimeCache(MutableMapping):
    """Run-local ordered storage for existing caller-managed eviction policies.

    Callers retain their existing locks and bounds. No scope clears another
    run's entries, including the implicit context used by direct helpers.
    """

    def __init__(self, *, structural=False):
        self._default = OrderedDict()
        self._identity = object()
        self._structural = structural

    def _current(self):
        scope = _RUNTIME_CACHES.get()
        if scope is None:
            return self._default
        caches = scope[1] if self._structural else scope[0]
        identity = self._identity
        if identity not in caches:
            caches[identity] = OrderedDict()
        return caches[identity]

    def __getitem__(self, key):
        return self._current()[key]

    def __setitem__(self, key, value):
        self._current()[key] = value

    def __delitem__(self, key):
        del self._current()[key]

    def __iter__(self):
        return iter(self._current())

    def __len__(self):
        return len(self._current())

    def __contains__(self, key):
        return key in self._current()

    def clear(self):
        self._current().clear()

    def move_to_end(self, key, last=True):
        self._current().move_to_end(key, last=last)

    def popitem(self, last=True):
        return self._current().popitem(last=last)
