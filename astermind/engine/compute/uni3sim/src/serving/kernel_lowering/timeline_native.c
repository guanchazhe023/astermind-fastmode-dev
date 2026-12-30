#ifdef MIDLAYER_INTERVAL_ABI
#include <Python.h>
#include <math.h>
#include <stdint.h>

const char *midlayer_interval_abi(void) { return MIDLAYER_INTERVAL_ABI; }

/* Check a single group of positions against this invocation's head.
 * Read live Python attributes, including descriptors, in the same order
 * as the Python loop. On a mismatch the caller regroups all positions. */
static PyObject *match_submission(PyObject *fields, PyObject *args) {
    PyObject *calls, *slots, *first, *name, *kind, *spec, *launches;
    if (!PyArg_UnpackTuple(args, "match_submission", 7, 7,
            &calls, &slots, &first, &name, &kind, &spec, &launches)) return NULL;
    if (!PyTuple_CheckExact(calls) || !PyTuple_CheckExact(slots) || !PyList_CheckExact(first)) {
        PyErr_SetString(PyExc_TypeError, "submission check requires tuple inputs and a list of names");
        return NULL;
    }
    PyObject *expected[] = {spec, launches, Py_None, Py_None};
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(slots); ++i) {
        Py_ssize_t index = PyLong_AsSsize_t(PyTuple_GET_ITEM(slots, i));
        if (index == -1 && PyErr_Occurred()) return NULL;
        PyObject *call = PyTuple_GetItem(calls, index);
        if (!call) return NULL;
        if ((PyObject *)Py_TYPE(call) != kind) Py_RETURN_FALSE;
        for (int j = 0; j < 4; ++j) {
            PyObject *field = PyObject_GetAttr(call, PyTuple_GET_ITEM(fields, j));
            if (!field) return NULL;
            int same = field == expected[j];
            Py_DECREF(field);
            if (!same) Py_RETURN_FALSE;
        }
        Py_INCREF(name);
        if (PyList_SetItem(first, index, name) < 0) return NULL;
    }
    Py_RETURN_TRUE;
}

PyObject *midlayer_submission_checker(PyObject *fields) {
    static PyMethodDef method = {"match_submission", match_submission, METH_VARARGS, NULL};
    if (!PyTuple_CheckExact(fields) || PyTuple_GET_SIZE(fields) != 4) {
        PyErr_SetString(PyExc_TypeError, "submission check requires four attribute names");
        return NULL;
    }
    return PyCFunction_New(&method, fields);
}

/* Keep the first occurrence of each value in the exact dictionary.
 * The caller owns the input throughout this GIL-held traversal. */
PyObject *midlayer_distinct_predictions(PyObject *predictions) {
    if (!PyDict_CheckExact(predictions)) {
        PyErr_SetString(PyExc_TypeError, "prediction identity scan requires a dictionary");
        return NULL;
    }
    PyObject *result = PyList_New(0);
    if (!result) return NULL;
    size_t n = (size_t)PyDict_Size(predictions);
    if (!n) return result;
    size_t count = n * 2 + 1;
    PyObject **seen = PyMem_Calloc(count, sizeof(*seen));
    if (!seen) {
        Py_DECREF(result);
        return PyErr_NoMemory();
    }
    PyObject *value;
    Py_ssize_t pos = 0;
    while (PyDict_Next(predictions, &pos, NULL, &value)) {
        size_t i = ((uintptr_t)value >> 4) % count;
        while (seen[i] && seen[i] != value) {
            if (++i == count) i = 0;
        }
        if (seen[i]) continue;
        seen[i] = value;
        if (PyList_Append(result, value)) {
            Py_CLEAR(result);
            break;
        }
    }
    PyMem_Free(seen);
    return result;
}

/* Use the actual rounded endpoints, including the subtraction of the
 * absolute origin. Only finite, exact Python floats enter this pass. */
struct event_time { double start, end, absolute; };

static int tied(double a, double b) {
    /* math.isclose(rel_tol=1e-12, abs_tol=1e-15) on finite values. */
    double difference = fabs(a - b);
    return difference <= 1e-15 || difference <= 1e-12 * fabs(a) || difference <= 1e-12 * fabs(b);
}

static int append_span(PyObject *row, double start, double end) {
    PyObject *span = Py_BuildValue("(dd)", start, end);
    if (!span) return -1;
    int status = PyList_Append(row, span);
    Py_DECREF(span);
    return status;
}

static PyObject *interval_summary(const struct event_time *times, PyObject *parents, PyObject *resources) {
    Py_ssize_t n = PyTuple_GET_SIZE(parents);
    PyObject *result = NULL, *lanes = NULL, *chain = NULL;
    if (!n || !PyTuple_CheckExact(resources)) {
        PyErr_SetString(PyExc_ValueError, "invalid expanded device activities");
        return NULL;
    }
    lanes = PyTuple_New(PyTuple_GET_SIZE(resources));
    chain = PyList_New(0);
    if (!lanes || !chain) goto done;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(resources); ++i) {
        PyObject *group = PyTuple_GET_ITEM(resources, i);
        if (!PyTuple_CheckExact(group) || PyTuple_GET_SIZE(group) != 2) goto invalid;
        PyObject *slots = PyTuple_GET_ITEM(group, 1);
        if (!PyTuple_CheckExact(slots) || !PyTuple_GET_SIZE(slots)) goto invalid;
        PyObject *row = PyList_New(0);
        if (!row) goto done;
        PyTuple_SET_ITEM(lanes, i, row);
        double start = 0., end = 0.;
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(slots); ++j) {
            Py_ssize_t k = PyLong_AsSsize_t(PyTuple_GET_ITEM(slots, j));
            if (k == -1 && PyErr_Occurred()) goto done;
            if (k < 0 || k >= n) goto invalid;
            if (!j || times[k].start > end) {
                if (j && append_span(row, start, end)) goto done;
                start = times[k].start;
            }
            end = times[k].end;
        }
        if (append_span(row, start, end)) goto done;
    }
    /* End ties use relative time. Parent ties use the absolute times
     * and the compiler's dependency-first order, just as _device_chain. */
    double elapsed = times[0].end;
    for (Py_ssize_t i = 1; i < n; ++i)
        if (times[i].end > elapsed) elapsed = times[i].end;
    Py_ssize_t slot = -1;
    int unique = 1;
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (tied(times[i].end, elapsed)) {
            if (slot < 0) slot = i;
            else unique = 0;
        }
    }
    while (slot >= 0) {
        PyObject *index = PyLong_FromSsize_t(slot);
        if (!index) goto done;
        int status = PyList_Append(chain, index);
        Py_DECREF(index);
        if (status) goto done;
        PyObject *row = PyTuple_GET_ITEM(parents, slot);
        if (!PyTuple_GET_SIZE(row)) break;
        double ready = 0.;
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(row); ++j) {
            Py_ssize_t k = PyLong_AsSsize_t(PyTuple_GET_ITEM(row, j));
            if (k == -1 && PyErr_Occurred()) goto done;
            if (k < 0 || k >= slot) goto invalid;
            if (!j || times[k].absolute > ready) ready = times[k].absolute;
        }
        Py_ssize_t next = -1;
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(row); ++j) {
            Py_ssize_t k = PyLong_AsSsize_t(PyTuple_GET_ITEM(row, j));
            if (k == -1 && PyErr_Occurred()) goto done;
            if (k < 0 || k >= slot) goto invalid;
            if (tied(times[k].absolute, ready)) {
                if (next < 0) next = k;
                else unique = 0;
            }
        }
        slot = next;
    }
    result = Py_BuildValue("(dOOO)", elapsed, chain, unique ? Py_True : Py_False, lanes);
    goto done;
invalid:
    PyErr_SetString(PyExc_ValueError, "invalid device interval slot");
done:
    Py_XDECREF(lanes); Py_XDECREF(chain);
    return result;
}

/* Copy static fields into a fresh public instance. The caller keeps the
 * current name and both endpoints alive throughout construction. */
static PyObject *bind_interval(PyObject *make, PyObject *type, PyObject *fields,
        PyObject *name, PyObject *start, PyObject *end,
        PyObject *id_key, PyObject *start_key, PyObject *end_key) {
    PyObject *spec = PyDict_Copy(fields), *result = NULL;
    if (!spec) return NULL;
    if ((!name || !PyDict_SetItem(spec, id_key, name)) &&
            !PyDict_SetItem(spec, start_key, start) && !PyDict_SetItem(spec, end_key, end)) {
        result = PyObject_CallOneArg(make, type);
        if (result && PyObject_GenericSetDict(result, spec, NULL)) Py_CLEAR(result);
    }
    Py_DECREF(spec);
    return result;
}

PyObject *midlayer_bind_intervals(PyObject *fields, PyObject *ports,
        PyObject *counts, PyObject *offsets, PyObject *make, PyObject *type) {
    const char *names[] = {"pool_name", "rank", "resource", "reserved_resource_ids",
                           "call_id", "start_time_s", "end_time_s"};
    PyObject *out = NULL, *keys[7] = {NULL}, *previous = NULL;
    if (!PyDict_CheckExact(fields) || !PyTuple_CheckExact(ports) ||
            !PyTuple_CheckExact(counts) || !PyTuple_CheckExact(offsets)) goto invalid;
    Py_ssize_t n = PyTuple_GET_SIZE(counts);
    if (PyTuple_GET_SIZE(ports) != n || n > PY_SSIZE_T_MAX / 2 ||
            PyTuple_GET_SIZE(offsets) != 2 * n) goto invalid;
    for (int j = 0; j < 7; ++j) {
        keys[j] = PyUnicode_InternFromString(names[j]);
        if (!keys[j]) goto done;
    }
    out = PyTuple_New(n);
    if (!out) goto done;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *row = PyTuple_GET_ITEM(counts, i);
        PyObject *port = PyTuple_GET_ITEM(ports, i);
        if (!PyTuple_CheckExact(port) || PyTuple_GET_SIZE(port) != 4 ||
                !PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 2) goto invalid;
        /* The scratch fields are local to this read. Consecutive calls
         * often refer to the same lane objects, even for different IDs. */
        for (int j = 0; j < 4; ++j) {
            PyObject *value = PyTuple_GET_ITEM(port, j);
            if ((!previous || PyTuple_GET_ITEM(previous, j) != value) &&
                    PyDict_SetItem(fields, keys[j], value)) goto failed;
        }
        previous = port;
        PyObject *interval = bind_interval(make, type, fields, PyTuple_GET_ITEM(row, 0),
            PyTuple_GET_ITEM(offsets, 2*i), PyTuple_GET_ITEM(offsets, 2*i+1),
            keys[4], keys[5], keys[6]);
        if (!interval) goto failed;
        PyTuple_SET_ITEM(out, i, interval);
    }
    goto done;
invalid:
    PyErr_SetString(PyExc_ValueError, "invalid saved device interval layout");
failed:
    Py_CLEAR(out);
done:
    for (int j = 0; j < 7; ++j) Py_XDECREF(keys[j]);
    return out;
}

/* Round each absolute endpoint before computing its relative offset.
 * Float subclasses and other number types retain Python dispatch. */
static PyObject *interval_offset(PyObject *absolute, PyObject *origin) {
    if (PyFloat_CheckExact(absolute) && PyFloat_CheckExact(origin))
        return PyFloat_FromDouble(PyFloat_AS_DOUBLE(absolute) - PyFloat_AS_DOUBLE(origin));
    return PyNumber_Subtract(absolute, origin);
}

/* Advance the ordered dependency lists with Python numeric semantics.
 * Only the interval fields are fixed. Keep all calendar decisions in the
 * original owner and call it for every physical transfer. */
PyObject *midlayer_expanded_intervals(PyObject *predecessors, PyObject *templates,
        PyObject *transfers, PyObject *resources_by_name, PyObject *prices, PyObject *make_interval, PyObject *interval_type,
        PyObject *reserve, PyObject *origin, PyObject *floor, PyObject *occurrences) {
    PyObject *result = NULL, *ends = NULL, *intervals = NULL, *waits = NULL;
    PyObject *prediction = NULL, *duration = NULL, *booking = NULL;
    PyObject *delay = NULL, *start_offset = NULL, *end_offset = NULL;
    struct event_time *times = NULL;
    PyObject *summary = NULL;
    const char *names[] = {"call_id", "t_total_s", "reserved_resource_ids",
                           "start_time_s", "end_time_s"};
    PyObject *keys[5] = {NULL}, *threshold = NULL;
    if (!PyTuple_CheckExact(predecessors) || !PyTuple_CheckExact(templates) ||
            !PyTuple_CheckExact(transfers) ||
            PyTuple_GET_SIZE(predecessors) != PyTuple_GET_SIZE(templates) ||
            PyTuple_GET_SIZE(predecessors) != PyTuple_GET_SIZE(transfers) ||
            (occurrences != Py_None && (!PyTuple_CheckExact(occurrences) ||
                PyTuple_GET_SIZE(occurrences) != PyTuple_GET_SIZE(templates)))) {
        PyErr_SetString(PyExc_ValueError, "invalid expanded interval layout");
        return NULL;
    }
    for (int i = 0; i < 5; ++i) {
        keys[i] = PyUnicode_InternFromString(names[i]);
        if (!keys[i]) goto done;
    }
    threshold = PyFloat_FromDouble(1e-15);
    if (!threshold) goto done;
    Py_ssize_t n = PyTuple_GET_SIZE(predecessors);
    /* With immutable ports the owner can bind interval objects on demand.
     * Retain both current offsets for every call, in submission order. */
    int offsets_only = make_interval == Py_None;
    if (offsets_only && n > PY_SSIZE_T_MAX / 2) {
        PyErr_NoMemory();
        goto done;
    }
    times = PyMem_Calloc(n, sizeof(*times));
    if (!times) { PyErr_NoMemory(); goto done; }
    int simple = PyFloat_CheckExact(origin);
    ends = PyTuple_New(n);
    intervals = PyTuple_New(offsets_only ? 2 * n : n);
    waits = PyDict_New();
    if (!ends || !intervals || !waits) goto done;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *parents = PyTuple_GET_ITEM(predecessors, i);
        PyObject *fields = PyTuple_GET_ITEM(templates, i);
        if (!PyTuple_CheckExact(parents) || !PyDict_CheckExact(fields)) {
            PyErr_SetString(PyExc_TypeError, "invalid expanded interval inputs");
            goto done;
        }
        PyObject *ready = floor;
        Py_ssize_t parent = -1;
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(parents); ++j) {
            Py_ssize_t k = PyLong_AsSsize_t(PyTuple_GET_ITEM(parents, j));
            if (k == -1 && PyErr_Occurred()) goto done;
            if (k < 0 || k >= i) {
                PyErr_SetString(PyExc_ValueError, "expected an earlier interval predecessor");
                goto done;
            }
            PyObject *candidate = PyTuple_GET_ITEM(ends, k);
            int later = PyFloat_CheckExact(candidate) && PyFloat_CheckExact(ready)
                ? PyFloat_AS_DOUBLE(candidate) > PyFloat_AS_DOUBLE(ready)
                : PyObject_RichCompareBool(candidate, ready, Py_GT);
            if (later < 0) goto done;
            if (later) {
                ready = candidate;
                parent = k;
            }
        }
        PyObject *name = PyDict_GetItemWithError(fields, keys[0]);
        PyObject *resources = PyDict_GetItemWithError(fields, keys[2]);
        if (!name || !resources) {
            PyErr_SetString(PyExc_ValueError, "missing expanded interval identity");
            goto done;
        }
        if (occurrences != Py_None) {
            PyObject *row = PyTuple_GET_ITEM(occurrences, i);
            if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 2) {
                PyErr_SetString(PyExc_ValueError, "invalid expanded interval occurrence");
                goto done;
            }
            name = PyTuple_GET_ITEM(row, 0);
        }
        prediction = PyObject_GetItem(prices, name);
        if (!prediction) goto done;
        duration = PyObject_GetAttr(prediction, keys[1]);
        if (!duration) goto done;
        PyObject *start = ready, *end;
        if (reserve != Py_None && PyTuple_GET_ITEM(transfers, i) == Py_True) {
            booking = PyObject_CallFunctionObjArgs(reserve, resources, ready, duration, NULL);
            if (!booking) goto done;
            if (!PyTuple_CheckExact(booking)) {
                PyObject *pair = PySequence_Tuple(booking);
                Py_CLEAR(booking);
                if (!pair) goto done;
                booking = pair;
            }
            if (PyTuple_GET_SIZE(booking) != 2) {
                PyErr_SetString(PyExc_ValueError, "calendar must return a start/end pair");
                goto done;
            }
            start = PyTuple_GET_ITEM(booking, 0);
            end = Py_NewRef(PyTuple_GET_ITEM(booking, 1));
        } else {
            end = PyFloat_CheckExact(ready) && PyFloat_CheckExact(duration)
                ? PyFloat_FromDouble(PyFloat_AS_DOUBLE(ready) + PyFloat_AS_DOUBLE(duration))
                : PyNumber_Add(ready, duration);
            if (!end) goto done;
        }
        PyTuple_SET_ITEM(ends, i, end);
        if (booking) {
            delay = PyNumber_Subtract(start, ready);
            if (!delay) goto done;
            int delayed = PyObject_RichCompareBool(delay, threshold, Py_GT);
            if (delayed < 0) goto done;
            if (delayed) {
                PyObject *index = PyLong_FromSsize_t(i);
                if (!index) goto done;
                int status = PyDict_SetItem(waits, index, delay);
                Py_DECREF(index);
                if (status < 0) goto done;
            }
            Py_CLEAR(delay);
        }
        /* Without a reservation, the winning predecessor has already
         * supplied this exact start relative to the same origin. */
        if (offsets_only && !booking && parent >= 0 && PyFloat_CheckExact(ready) && PyFloat_CheckExact(origin))
            start_offset = Py_NewRef(PyTuple_GET_ITEM(intervals, 2*parent + 1));
        else
            start_offset = interval_offset(start, origin);
        if (!start_offset) goto done;
        end_offset = interval_offset(end, origin);
        if (!end_offset) goto done;
        if (simple && PyFloat_CheckExact(start_offset) && PyFloat_CheckExact(end_offset) && PyFloat_CheckExact(end)) {
            struct event_time row = {PyFloat_AS_DOUBLE(start_offset), PyFloat_AS_DOUBLE(end_offset), PyFloat_AS_DOUBLE(end)};
            simple = isfinite(row.start) && isfinite(row.end) && isfinite(row.absolute);
            times[i] = row;
        } else {
            simple = 0;
        }
        if (offsets_only) {
            PyTuple_SET_ITEM(intervals, 2*i, start_offset);
            PyTuple_SET_ITEM(intervals, 2*i + 1, end_offset);
            start_offset = end_offset = NULL;
        } else {
            PyObject *interval = bind_interval(make_interval, interval_type, fields,
                occurrences == Py_None ? NULL : name, start_offset, end_offset, keys[0], keys[3], keys[4]);
            if (!interval) goto done;
            PyTuple_SET_ITEM(intervals, i, interval);
        }
        Py_CLEAR(prediction); Py_CLEAR(duration); Py_CLEAR(booking);
        Py_CLEAR(start_offset); Py_CLEAR(end_offset);
    }
    summary = simple ? interval_summary(times, predecessors, resources_by_name) : Py_NewRef(Py_None);
    if (summary) result = PyTuple_Pack(4, intervals, ends, waits, summary);
done:
    PyMem_Free(times);
    Py_XDECREF(summary);
    Py_XDECREF(prediction); Py_XDECREF(duration); Py_XDECREF(booking);
    Py_XDECREF(delay); Py_XDECREF(start_offset); Py_XDECREF(end_offset);
    for (int i = 0; i < 5; ++i) Py_XDECREF(keys[i]);
    Py_XDECREF(threshold);
    Py_XDECREF(ends); Py_XDECREF(intervals); Py_XDECREF(waits);
    return result;
}

#endif

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct summary_plan {
    int32_t occurrence_count;
    int32_t call_count;
    int32_t resource_count;
    int32_t record_count;
    int32_t repeat_count;
    const int32_t *call_index;
    const int32_t *dependency_offsets;
    const int32_t *dependencies;
    const int32_t *resource_offsets;
    const int32_t *resources;
    const int32_t *repeat_slot;
    const int32_t *repeat_first;
    const int32_t *repeat_last;
    const int32_t *record_slot;
};

/* Kind 3 is a prepare operation whose completion gates this graph node. */
enum host_operation { PREPARE = 0, EAGER = 1, REPLAY = 2, GRAPH_UPDATE = 3 };

struct host_program {
    int32_t lane_count;
    int32_t identity_count;
    int32_t operation_count;
    const int32_t *offsets;
    const int32_t *lanes;
    const int32_t *kinds;
    const int32_t *identities;
    const int32_t *sync_before_replay;
    const int32_t *extra_enqueues;
    const double *services;
};

static void store_big_endian_double(unsigned char *output, double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    for (int index = 0; index < 8; ++index) {
        output[index] = (unsigned char)(bits >> (56 - 8 * index));
    }
}

int midlayer_summary_timeline(const struct summary_plan *plan,
        const double *durations, double origin, double device_start, int host_timing,
        const double *static_host_ready, const double *launch_gaps,
        const struct host_program *host,
        double *maximum_end, double *maximum_device_end, double *repeat_bounds,
        double *launch_cpu_time_s, double *launch_critical_path_s, double *host_finish,
        int32_t *eager_dispatch_count, int32_t *graph_replay_count, int32_t *launch_kinds,
        unsigned char *records) {
    const int32_t occurrences = plan->occurrence_count;
    const int32_t repeats = plan->repeat_count;
    double *resource_end = NULL, *device_resource_end = NULL;
    double *end_by_slot = NULL, *device_end_by_slot = NULL;
    unsigned char *first_seen = NULL, *last_seen = NULL;
    double *host_ready = NULL, *host_service = NULL, *graph_ready = NULL;
    unsigned char *graph_seen = NULL;
    double *prior_device_end = NULL;
    int status = 1;
    *maximum_end = origin;
    *maximum_device_end = device_start;
    *host_finish = origin;
    *launch_cpu_time_s = 0.0;
    *launch_critical_path_s = 0.0;
    *eager_dispatch_count = 0;
    *graph_replay_count = 0;
    *launch_kinds = 0;
    if (occurrences <= 0 || plan->call_count <= 0 || plan->resource_count <= 0
            || plan->record_count < 0 || plan->record_count > occurrences
            || (plan->record_count && !records) || repeats < 0) return 2;
    resource_end = malloc((size_t)plan->resource_count * sizeof(*resource_end));
    end_by_slot = malloc((size_t)occurrences * sizeof(*end_by_slot));
    first_seen = calloc((size_t)(repeats > 0 ? repeats : 1), 1);
    last_seen = calloc((size_t)(repeats > 0 ? repeats : 1), 1);
    if (host_timing) {
        device_resource_end = malloc((size_t)plan->resource_count * sizeof(*device_resource_end));
        device_end_by_slot = malloc((size_t)occurrences * sizeof(*device_end_by_slot));
    }
    if (host != NULL) {
        prior_device_end = malloc((size_t)host->lane_count * sizeof(*prior_device_end));
        host_ready = calloc((size_t)(host->lane_count > 0 ? host->lane_count : 1), sizeof(*host_ready));
        host_service = calloc((size_t)(host->lane_count > 0 ? host->lane_count : 1), sizeof(*host_service));
        graph_ready = calloc((size_t)(host->identity_count > 0 ? host->identity_count : 1), sizeof(*graph_ready));
        graph_seen = calloc((size_t)(host->identity_count > 0 ? host->identity_count : 1), 1);
    }
    if (resource_end == NULL || end_by_slot == NULL
            || first_seen == NULL || last_seen == NULL
            || (host_timing && (device_resource_end == NULL || device_end_by_slot == NULL))
            || (host != NULL && (host_ready == NULL || host_service == NULL
                || graph_ready == NULL || graph_seen == NULL || prior_device_end == NULL))) {
        status = 3;
        goto done;
    }
    for (int32_t resource = 0; resource < plan->resource_count; ++resource) {
        resource_end[resource] = device_start;
        if (host_timing) device_resource_end[resource] = device_start;
    }
    for (int32_t lane = 0; host != NULL && lane < host->lane_count; ++lane) {
        host_ready[lane] = origin;
        prior_device_end[lane] = device_start;
    }
    for (int32_t slot = 0; slot < occurrences; ++slot) {
        const int32_t index = plan->call_index[slot];
        if (index < 0 || index >= plan->call_count) { status = 4; goto done; }
        const double duration = durations[index];
        const int32_t resource_begin = plan->resource_offsets[slot];
        const int32_t resource_stop = plan->resource_offsets[slot + 1];
        const int32_t dependency_begin = plan->dependency_offsets[slot];
        const int32_t dependency_stop = plan->dependency_offsets[slot + 1];
        if (resource_begin < 0 || resource_stop < resource_begin
                || resource_stop - resource_begin < 1
                || dependency_begin < 0 || dependency_stop < dependency_begin) {
            status = 5;
            goto done;
        }
        const int32_t *resources = plan->resources + resource_begin;
        if (resources[0] < 0 || resources[0] >= plan->resource_count) { status = 6; goto done; }
        double ready = resource_end[resources[0]];
        double device_ready = host_timing ? device_resource_end[resources[0]] : 0.0;
        for (int32_t cursor = 1; cursor < resource_stop - resource_begin; ++cursor) {
            const int32_t resource = resources[cursor];
            if (resource < 0 || resource >= plan->resource_count) { status = 6; goto done; }
            if (resource_end[resource] > ready) ready = resource_end[resource];
            if (host_timing && device_resource_end[resource] > device_ready) {
                device_ready = device_resource_end[resource];
            }
        }
        for (int32_t cursor = dependency_begin; cursor < dependency_stop; ++cursor) {
            const int32_t dependency = plan->dependencies[cursor];
            if (dependency < 0 || dependency >= slot) { status = 7; goto done; }
            if (end_by_slot[dependency] > ready) ready = end_by_slot[dependency];
            if (host_timing && device_end_by_slot[dependency] > device_ready) {
                device_ready = device_end_by_slot[dependency];
            }
        }
        if (host_timing) {
            ready += launch_gaps[slot];
            device_ready += launch_gaps[slot];
            const double device_end = device_ready + duration;
            device_end_by_slot[slot] = device_end;
            if (device_end > *maximum_device_end) *maximum_device_end = device_end;
            for (int32_t cursor = 0; cursor < resource_stop - resource_begin; ++cursor) {
                device_resource_end[resources[cursor]] = device_end;
            }
            if (host != NULL) {
                for (int32_t operation = host->offsets[slot]; operation < host->offsets[slot + 1]; ++operation) {
                    const int32_t lane = host->lanes[operation];
                    const int32_t kind = host->kinds[operation];
                    const int32_t identity = host->identities[operation];
                    if (lane < 0 || lane >= host->lane_count || kind < PREPARE || kind > GRAPH_UPDATE) {
                        status = 10;
                        goto done;
                    }
                    double host_start = host_ready[lane];
                    double host_end;
                    if (kind == REPLAY && (identity < 0 || identity >= host->identity_count)) {
                        status = 11;
                        goto done;
                    }
                    if (kind == REPLAY && graph_seen[identity]) {
                        host_end = graph_ready[identity];
                    } else {
                        if (kind == REPLAY && host->sync_before_replay[operation]) {
                            if (device_ready > host_start) host_start = device_ready;
                            if (prior_device_end[lane] > host_start) host_start = prior_device_end[lane];
                        }
                        host_end = host_start + host->services[operation];
                        host_ready[lane] = host_end;
                        host_service[lane] += host->services[operation];
                        *launch_cpu_time_s += host->services[operation];
                        if (kind == REPLAY) {
                            graph_ready[identity] = host_end;
                            graph_seen[identity] = 1;
                            ++*graph_replay_count;
                            *launch_kinds |= 4;
                        } else if (kind == EAGER) {
                            *eager_dispatch_count += host->extra_enqueues[operation];
                            *launch_kinds |= 2;
                        } else {
                            *launch_kinds |= 1;
                            if (host->extra_enqueues[operation]) {
                                *eager_dispatch_count += host->extra_enqueues[operation];
                                *launch_kinds |= 2;
                            }
                        }
                    }
                    if (kind != PREPARE && host_end > ready) ready = host_end;
                }
            } else if (static_host_ready[slot] > ready) {
                ready = static_host_ready[slot];
            }
        }
        const double end = ready + duration;
        end_by_slot[slot] = end;
        if (end > *maximum_end) *maximum_end = end;
        for (int32_t cursor = 0; cursor < resource_stop - resource_begin; ++cursor) {
            resource_end[resources[cursor]] = end;
        }
        /* A stream barrier waits for all earlier work on this lane,
         * including calls on other resources and host enqueue delays. */
        if (host != NULL) {
            for (int32_t op = host->offsets[slot]; op < host->offsets[slot + 1]; ++op) {
                const int32_t lane = host->lanes[op];
                if (end > prior_device_end[lane]) prior_device_end[lane] = end;
            }
        }
        const int32_t record = plan->record_slot[slot];
        if (record == -1) continue;
        const int32_t repeat = plan->repeat_slot[slot];
        if (record < 0 || record >= plan->record_count || repeat < 0 || repeat >= repeats) { status = 8; goto done; }
        const double start_interval = ready - origin;
        const double end_interval = end - origin;
        if (plan->repeat_first[slot]) {
            if (!first_seen[repeat] || start_interval < repeat_bounds[2 * repeat]) {
                repeat_bounds[2 * repeat] = start_interval;
            }
            first_seen[repeat] = 1;
        }
        if (plan->repeat_last[slot]) {
            if (!last_seen[repeat] || end_interval > repeat_bounds[2 * repeat + 1]) {
                repeat_bounds[2 * repeat + 1] = end_interval;
            }
            last_seen[repeat] = 1;
        }
        const size_t offset = (size_t)record * 16;
        store_big_endian_double(records + offset, start_interval);
        store_big_endian_double(records + offset + 8, end_interval);
    }
    for (int32_t repeat = 0; repeat < repeats; ++repeat) {
        if (!first_seen[repeat] || !last_seen[repeat]) { status = 9; goto done; }
    }
    for (int32_t lane = 0; host != NULL && lane < host->lane_count; ++lane) {
        if (host_ready[lane] > *host_finish) *host_finish = host_ready[lane];
        if (host_service[lane] > *launch_critical_path_s) {
            *launch_critical_path_s = host_service[lane];
        }
    }
    status = 0;
done:
    free(resource_end);
    free(device_resource_end);
    free(end_by_slot);
    free(device_end_by_slot);
    free(first_seen);
    free(last_seen);
    free(prior_device_end);
    free(host_ready);
    free(host_service);
    free(graph_ready);
    free(graph_seen);
    return status;
}

/* The same earliest-ready queue recurrence used by the public Python owner.
 * Only integer DAG/resource structure is compiled here; every duration and
 * every added resource predecessor belongs to the current invocation. */
struct order_item { double time; int32_t position, group, version; };
struct order_heap { struct order_item *items; size_t size, capacity; };
static int order_less(struct order_item a, struct order_item b) {
    if (a.time != b.time) return a.time < b.time;
    if (a.position != b.position) return a.position < b.position;
    if (a.group != b.group) return a.group < b.group;
    return a.version < b.version;
}
static int order_push(struct order_heap *heap, struct order_item value) {
    if (heap->size == heap->capacity) {
        size_t capacity = heap->capacity ? heap->capacity * 2 : 8;
        void *items = realloc(heap->items, capacity * sizeof(*heap->items));
        if (items == NULL) return 0;
        heap->items = items; heap->capacity = capacity;
    }
    size_t index = heap->size++;
    while (index) {
        size_t parent = (index - 1) / 2;
        if (!order_less(value, heap->items[parent])) break;
        heap->items[index] = heap->items[parent]; index = parent;
    }
    heap->items[index] = value; return 1;
}
static struct order_item order_pop(struct order_heap *heap) {
    struct order_item first = heap->items[0], value = heap->items[--heap->size];
    size_t index = 0;
    while (index * 2 + 1 < heap->size) {
        size_t child = index * 2 + 1;
        if (child + 1 < heap->size && order_less(heap->items[child + 1], heap->items[child])) ++child;
        if (!order_less(heap->items[child], value)) break;
        heap->items[index] = heap->items[child]; index = child;
    }
    if (heap->size) heap->items[index] = value;
    return first;
}
struct order_state {
    const int32_t *group_offsets, *group_resources;
    double *resource_ready;
    struct order_heap *waiting, *eligible, ready;
    int32_t *versions;
};
static int order_head(struct order_state *s, int32_t group, struct order_item *head, int *eligible) {
    double time = 0.0;
    for (int32_t i = s->group_offsets[group]; i < s->group_offsets[group + 1]; ++i)
        if (s->resource_ready[s->group_resources[i]] > time) time = s->resource_ready[s->group_resources[i]];
    struct order_heap *waiting = &s->waiting[group], *available = &s->eligible[group];
    while (waiting->size && waiting->items[0].time <= time) {
        struct order_item item = order_pop(waiting); item.time = 0.0;
        if (!order_push(available, item)) return -1;
    }
    if (available->size) {
        *head = available->items[0]; head->time = time; *eligible = 1;
    } else if (waiting->size) {
        *head = waiting->items[0]; *eligible = 0;
    } else return 0;
    head->group = group; head->version = s->versions[group]; return 1;
}
static int order_enqueue(struct order_state *s, int32_t group) {
    struct order_item head; int eligible;
    ++s->versions[group];
    int found = order_head(s, group, &head, &eligible);
    return found < 0 ? 0 : found == 0 || order_push(&s->ready, head);
}
int midlayer_earliest_ready_order(int32_t count, int32_t resource_count, int32_t group_count,
        const int32_t *dependency_offsets, const int32_t *dependencies,
        const int32_t *resource_offsets, const int32_t *resources,
        const int32_t *call_groups, const int32_t *group_offsets, const int32_t *group_resources,
        const double *durations, const double *dependency_lags, int32_t *resource_predecessors) {
    if (count <= 0 || resource_count <= 0 || group_count <= 0) return 2;
    int status = 1;
    struct order_state s = {0};
    s.group_offsets = group_offsets; s.group_resources = group_resources;
    s.resource_ready = calloc((size_t)resource_count, sizeof(double));
    s.waiting = calloc((size_t)group_count, sizeof(struct order_heap));
    s.eligible = calloc((size_t)group_count, sizeof(struct order_heap));
    s.versions = calloc((size_t)group_count, sizeof(int32_t));
    int32_t *indegree = calloc((size_t)count, sizeof(int32_t));
    int32_t *last_call = malloc((size_t)resource_count * sizeof(int32_t));
    int32_t *successor_offsets = calloc((size_t)count + 1, sizeof(int32_t));
    int32_t *cursor = calloc((size_t)count, sizeof(int32_t));
    int32_t *successors = malloc((size_t)(dependency_offsets[count] + 1) * sizeof(int32_t));
    double *lags = dependency_lags ? malloc((size_t)(dependency_offsets[count] + 1) * sizeof(double)) : NULL;
    double *dependency_end = calloc((size_t)count, sizeof(double));
    if (!s.resource_ready || !s.waiting || !s.eligible || !s.versions || !indegree || !last_call
            || !successor_offsets || !cursor || !successors || (dependency_lags && !lags) || !dependency_end) goto done;
    for (int32_t r = 0; r < resource_count; ++r) last_call[r] = -1;
    for (int32_t call = 0; call < count; ++call) {
        indegree[call] = dependency_offsets[call + 1] - dependency_offsets[call];
        for (int32_t d = dependency_offsets[call]; d < dependency_offsets[call + 1]; ++d)
            ++successor_offsets[dependencies[d] + 1];
    }
    for (int32_t i = 1; i <= count; ++i) successor_offsets[i] += successor_offsets[i - 1];
    memcpy(cursor, successor_offsets, (size_t)count * sizeof(int32_t));
    for (int32_t call = 0; call < count; ++call) {
        for (int32_t d = dependency_offsets[call]; d < dependency_offsets[call + 1]; ++d) {
            int32_t position = cursor[dependencies[d]]++;
            successors[position] = call;
            if (lags) lags[position] = dependency_lags[d];
        }
        if (!indegree[call] && !order_push(&s.waiting[call_groups[call]],
                (struct order_item){0.0, call, 0, 0})) goto done;
    }
    for (int32_t g = 0; g < group_count; ++g) if (!order_enqueue(&s, g)) goto done;
    int32_t scheduled = 0;
    while (s.ready.size) {
        struct order_item queued = order_pop(&s.ready), head;
        int32_t group = queued.group; int eligible;
        if (queued.version != s.versions[group]) continue;
        int found = order_head(&s, group, &head, &eligible);
        if (found < 0) goto done;
        if (!found) continue;
        if (head.time != queued.time || head.position != queued.position) {
            if (!order_enqueue(&s, group)) goto done;
            continue;
        }
        order_pop(eligible ? &s.eligible[group] : &s.waiting[group]);
        int32_t call = head.position;
        double end = head.time + durations[call];
        /* Durations have already passed the Python public finite boundary. */
        if (end > 1.7976931348623157e308) { status = 3; goto done; }
        for (int32_t i = resource_offsets[call]; i < resource_offsets[call + 1]; ++i) {
            int32_t resource = resources[i];
            resource_predecessors[i] = last_call[resource];
            s.resource_ready[resource] = end; last_call[resource] = call;
        }
        ++scheduled;
        if (!order_enqueue(&s, group)) goto done;
        for (int32_t i = successor_offsets[call]; i < successor_offsets[call + 1]; ++i) {
            int32_t child = successors[i];
            /* Propagation delays a data edge after the sender releases its resources. */
            double arrival = lags ? end + lags[i] : end;
            if (arrival > dependency_end[child]) dependency_end[child] = arrival;
            if (!--indegree[child]) {
                int32_t child_group = call_groups[child];
                if (!order_push(&s.waiting[child_group],
                        (struct order_item){dependency_end[child], child, 0, 0})
                        || !order_enqueue(&s, child_group)) goto done;
            }
        }
    }
    status = scheduled == count ? 0 : 4;
done:
    if (s.waiting) for (int32_t i = 0; i < group_count; ++i) free(s.waiting[i].items);
    if (s.eligible) for (int32_t i = 0; i < group_count; ++i) free(s.eligible[i].items);
    free(s.waiting); free(s.eligible); free(s.ready.items); free(s.versions); free(s.resource_ready);
    free(indegree); free(last_call); free(successor_offsets); free(cursor); free(successors); free(lags); free(dependency_end);
    return status;
}
