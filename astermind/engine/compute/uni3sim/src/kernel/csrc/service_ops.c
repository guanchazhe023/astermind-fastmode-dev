/* Evaluate a bounded scalar program. Indices -nargs..-1 denote inputs,
 * nonnegative indices denote earlier operations. No computed value survives
 * this call. The Python caller holds the GIL for field reads and math.fsum. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Encode compact object streams in the order used by lru_sim.c. Keep
 * the program intact. Only the scratch intervals for checking whether a
 * key has two different sizes can be joined, and only on an exact union.
 * The Python parser diagnoses out-of-domain inputs in source order. */
static int64_t loop_word(PyObject *word) {
    if (!PyLong_CheckExact(word)) return -1;
    int overflow;
    long long value = PyLong_AsLongLongAndOverflow(word, &overflow);
    return overflow ? -1 : value;
}

static int append_extent(PyObject *extents, int64_t lo, int64_t hi, int64_t size, int64_t keys) {
    PyObject *row = Py_BuildValue("(LLLL)", (long long)lo, (long long)hi,
                                  (long long)size, (long long)keys);
    if (!row) return -1;
    int status = PyList_Append(extents, row);
    Py_DECREF(row);
    return status;
}

static PyObject *object_streams(PyObject *self, PyObject *args) {
    PyObject *groups, *stages;
    if (!PyArg_UnpackTuple(args, "object_streams", 2, 2, &groups, &stages)) return NULL;
    int64_t stage_count = loop_word(stages);
    if (stage_count <= 0 || !PyTuple_CheckExact(groups) || !PyTuple_GET_SIZE(groups)) Py_RETURN_NONE;
    const Py_ssize_t limit = PY_SSIZE_T_MAX / sizeof(int64_t);
    Py_ssize_t words = 0;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(groups); ++i) {
        PyObject *group = PyTuple_GET_ITEM(groups, i);
        if (!PyTuple_CheckExact(group) || PyTuple_GET_SIZE(group) != 3) Py_RETURN_NONE;
        PyObject *streams = PyTuple_GET_ITEM(group, 2);
        if (!PyTuple_CheckExact(streams) || !PyTuple_GET_SIZE(streams) ||
                words > limit - 3 || PyTuple_GET_SIZE(streams) > (limit - words - 3) / 8) Py_RETURN_NONE;
        words += 3 + 8 * PyTuple_GET_SIZE(streams);
    }
    PyObject *packed = PyBytes_FromStringAndSize(NULL, words * sizeof(int64_t));
    if (!packed) return NULL;
    PyObject *extents = PyList_New(0), *result = NULL;
    if (!extents) goto done;
    char *dst = PyBytes_AS_STRING(packed);
    int64_t remaining = INT64_MAX, lo = 0, hi = 0, width = 0, keys = 0;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(groups); ++i) {
        PyObject *group = PyTuple_GET_ITEM(groups, i), *streams = PyTuple_GET_ITEM(group, 2);
        int64_t repeat = loop_word(PyTuple_GET_ITEM(group, 0)), stage = loop_word(PyTuple_GET_ITEM(group, 1));
        if (repeat <= 0 || stage < 0 || stage >= stage_count) goto done;
        int64_t header[] = {repeat, stage, PyTuple_GET_SIZE(streams)};
        memcpy(dst, header, sizeof(header));
        dst += sizeof(header);
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(streams); ++j) {
            PyObject *stream = PyTuple_GET_ITEM(streams, j);
            if (!PyTuple_CheckExact(stream) || PyTuple_GET_SIZE(stream) != 8) goto done;
            int64_t d[8];
            for (int k = 0; k < 8; ++k) {
                d[k] = loop_word(PyTuple_GET_ITEM(stream, k));
                if (d[k] < 0) goto done;
            }
            int64_t base = d[0], stride = d[1], count = d[2], size = d[3];
            if (!count || !size || size > INT32_MAX || d[4] != size ||
                    !d[5] || d[5] > size || !d[6] || d[6] > size || d[7] > 1 ||
                    (d[7] && (d[5] != size || d[6] != size))) goto done;
            /* Each request is bounded by its full object. The aggregate
             * physical limit also bounds requested bytes and key counts. */
            if (count > remaining / size / repeat || base > INT64_MAX - count ||
                    (stride && (stride < count || repeat - 1 > (INT64_MAX - count - base) / stride))) goto done;
            remaining -= count * size * repeat;
            int64_t end = base + (repeat - 1) * stride + count;
            if (width != size || base > hi || end < lo) {
                if (keys && append_extent(extents, lo, hi, width, keys) < 0) goto done;
                lo = base;
                hi = end;
                width = size;
                keys = 0;
            }
            if (base < lo) lo = base;
            if (end > hi) hi = end;
            keys += stride ? count * repeat : count;
            memcpy(dst, d, sizeof(d));
            dst += sizeof(d);
        }
    }
    if (append_extent(extents, lo, hi, width, keys) < 0) goto done;
    result = PyTuple_Pack(2, packed, extents);
done:
    Py_XDECREF(extents);
    Py_DECREF(packed);
    if (!result && !PyErr_Occurred()) Py_RETURN_NONE;
    return result;
}

PyObject *midlayer_object_streams(PyObject *library) {
    static PyMethodDef method = {"object_streams", object_streams, METH_VARARGS, NULL};
    return PyCFunction_New(&method, library);
}

/* Resolve exact identities before Python compares complete demand values.
 * The enclosing tuples keep all stage objects alive for this entire call. */
static PyObject *stage_slots(PyObject *self, PyObject *rows) {
    if (!PyTuple_CheckExact(rows)) {
        PyErr_SetString(PyExc_TypeError, "pipeline layouts must be a tuple");
        return NULL;
    }
    PyObject *labels = PyDict_New(), *objects = PyList_New(0);
    PyObject *codes = PyTuple_New(PyTuple_GET_SIZE(rows)), *result = NULL;
    if (!labels || !objects || !codes) goto done;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(rows); ++i) {
        PyObject *source = PyTuple_GET_ITEM(rows, i);
        if (!PyTuple_CheckExact(source)) {
            PyErr_SetString(PyExc_TypeError, "pipeline stages must be a tuple");
            goto done;
        }
        PyObject *row = PyTuple_New(PyTuple_GET_SIZE(source));
        if (!row) goto done;
        PyTuple_SET_ITEM(codes, i, row);
        for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(source); ++j) {
            PyObject *stage = PyTuple_GET_ITEM(source, j);
            PyObject *key = PyLong_FromVoidPtr(stage);
            if (!key) goto done;
            PyObject *value = PyDict_GetItemWithError(labels, key);
            if (value) {
                Py_INCREF(value);
            } else {
                if (PyErr_Occurred()) {
                    Py_DECREF(key);
                    goto done;
                }
                value = PyLong_FromSsize_t(PyList_GET_SIZE(objects));
                if (!value || PyList_Append(objects, stage) < 0 || PyDict_SetItem(labels, key, value) < 0) {
                    Py_XDECREF(value);
                    Py_DECREF(key);
                    goto done;
                }
            }
            Py_DECREF(key);
            PyTuple_SET_ITEM(row, j, value);
        }
    }
    result = PyTuple_Pack(2, objects, codes);
done:
    Py_XDECREF(labels);
    Py_XDECREF(objects);
    Py_XDECREF(codes);
    return result;
}

PyObject *midlayer_stage_slots(PyObject *library) {
    static PyMethodDef method = {"stage_slots", stage_slots, METH_O, NULL};
    return PyCFunction_New(&method, library);
}

/* Solve one checked, single-visit chain. Its two clocks per stage are
 * returned as native doubles without building two dictionaries for every
 * worker. Named views are published by the diagnostic reader. */
static PyObject *indexed_task_clock(PyObject *self, PyObject *args) {
    PyObject *stages, *state, *prices, *indices;
    if (!PyArg_UnpackTuple(args, "indexed_task_clock", 4, 4, &stages, &state, &prices, &indices)) return NULL;
    if (!PyTuple_CheckExact(stages) || !PyTuple_GET_SIZE(stages) || !PyTuple_CheckExact(prices) ||
            !PyTuple_CheckExact(indices) || PyTuple_GET_SIZE(stages) != PyTuple_GET_SIZE(indices) ||
            !PyTuple_CheckExact(state) || PyTuple_GET_SIZE(state) < 2) Py_RETURN_NONE;
    Py_ssize_t width = PyTuple_GET_SIZE(state) - 1, n = PyTuple_GET_SIZE(indices);
    if (n > PY_SSIZE_T_MAX / (2 * sizeof(double)) || width >= PY_SSIZE_T_MAX / sizeof(double)) Py_RETURN_NONE;
    double *clocks = PyMem_New(double, width + 1);
    if (!clocks) return PyErr_NoMemory();
    PyObject *names = PySet_New(NULL), *result = NULL;
    PyObject *bounds = PyBytes_FromStringAndSize(NULL, n * 2 * sizeof(double));
    PyObject *output = PyTuple_New(width + 1);
    if (!names || !bounds || !output) goto done;
    for (Py_ssize_t i = 0; i <= width; ++i) {
        if (!PyFloat_CheckExact(PyTuple_GET_ITEM(state, i))) goto done;
        clocks[i] = PyFloat_AS_DOUBLE(PyTuple_GET_ITEM(state, i));
    }
    double first = 0., end = clocks[width];
    PyObject *previous = Py_None;
    char *dst = PyBytes_AS_STRING(bounds);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *index = PyTuple_GET_ITEM(indices, i);
        if (!PyLong_CheckExact(index)) goto done;
        Py_ssize_t code = PyLong_AsSsize_t(index);
        if (code < 0 || code >= PyTuple_GET_SIZE(prices)) goto done;
        PyObject *row = PyTuple_GET_ITEM(prices, code);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 6 ||
                PyTuple_GET_ITEM(row, 0) != PyTuple_GET_ITEM(stages, i)) goto done;
        PyObject *name = PyTuple_GET_ITEM(row, 1), *slot = PyTuple_GET_ITEM(row, 2);
        PyObject *duration = PyTuple_GET_ITEM(row, 3), *occupancy = PyTuple_GET_ITEM(row, 4);
        PyObject *parent = PyTuple_GET_ITEM(row, 5);
        if (!PyUnicode_CheckExact(name) || !PyLong_CheckExact(slot) ||
                !PyFloat_CheckExact(duration) || !PyFloat_CheckExact(occupancy)) goto done;
        if (parent != Py_None && (!PyUnicode_CheckExact(parent) || !i ||
                PyObject_RichCompareBool(previous, parent, Py_EQ) != 1)) goto done;
        Py_ssize_t port = PyLong_AsSsize_t(slot);
        if (port < 0 || port >= width || PySet_Add(names, name) < 0 || PySet_GET_SIZE(names) != i + 1) goto done;
        /* Ties keep the port clock. The release is independent of the
         * completion and may be later than the next stage start. */
        double t = end > clocks[port] ? end : clocks[port];
        end = t + PyFloat_AS_DOUBLE(duration);
        if (t < 0. || !isfinite(t) || !isfinite(end) || end < t) goto done;
        if (!i) first = t;
        memcpy(dst, &t, sizeof(double));
        memcpy(dst + n * sizeof(double), &end, sizeof(double));
        dst += sizeof(double);
        clocks[port] = t + PyFloat_AS_DOUBLE(occupancy);
        previous = name;
    }
    clocks[width] = 0.;
    for (Py_ssize_t i = 0; i <= width; ++i) {
        PyObject *value = PyFloat_FromDouble(clocks[i]);
        if (!value) goto done;
        PyTuple_SET_ITEM(output, i, value);
    }
    result = Py_BuildValue("(OOdd)", output, bounds, first, end);
done:
    PyMem_Free(clocks);
    Py_XDECREF(names);
    Py_XDECREF(bounds);
    Py_XDECREF(output);
    if (result || PyErr_Occurred()) return result;
    Py_RETURN_NONE;
}

PyObject *midlayer_indexed_task_clock(PyObject *library) {
    static PyMethodDef method = {"indexed_task_clock", indexed_task_clock, METH_VARARGS, NULL};
    return PyCFunction_New(&method, library);
}

/* Keep this order in sync with _service_program.py. */
enum operation { ADD, SUB, MUL, DIV, MAXIMUM, SUM, NEXT, ULP, LT, LE, GT, GE, EQ, NE };

static int32_t read_op(const char *p) {
    int32_t n;
    memcpy(&n, p, sizeof n);
    return n;
}

static int load_inputs(PyObject *args, double *slots) {
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(args); ++i) {
        PyObject *arg = PyTuple_GET_ITEM(args, i);
        if (PyFloat_CheckExact(arg)) {
            slots[i] = PyFloat_AS_DOUBLE(arg);
        } else {
            if (!PyTuple_CheckExact(arg) || PyTuple_GET_SIZE(arg) != 2)
                return 0;
            PyObject *field = PyObject_GetItem(PyTuple_GET_ITEM(arg, 0),
                                               PyTuple_GET_ITEM(arg, 1));
            if (!field) return 0;
            int valid = PyFloat_CheckExact(field);
            if (valid) slots[i] = PyFloat_AS_DOUBLE(field);
            Py_DECREF(field);
            if (!valid) return 0;
        }
        /* Unbounded queue credits and unreachable max-plus states use
         * positive and negative infinity respectively. */
        if (isnan(slots[i])) return 0;
    }
    return 1;
}

static PyObject *gather(const char *p, int count, int nargs, int next,
                        const double *slots) {
    PyObject *items = PyTuple_New(count);
    if (!items) return NULL;
    for (int i = 0; i < count; ++i, p += 4) {
        int64_t j = (int64_t)read_op(p) + nargs;
        if (j < 0 || j >= next) {
            Py_DECREF(items);
            return NULL;
        }
        PyObject *value = PyFloat_FromDouble(slots[j]);
        if (!value) {
            Py_DECREF(items);
            return NULL;
        }
        PyTuple_SET_ITEM(items, i, value);
    }
    return items;
}

PyObject *midlayer_evaluate_services(PyObject *program, PyObject *args, PyObject *fsum) {
    if (!PyBytes_CheckExact(program) || !PyTuple_CheckExact(args)) goto malformed;
    Py_ssize_t size = PyBytes_GET_SIZE(program);
    if (size < 8 || size % 4 || size > 16777216 || PyTuple_GET_SIZE(args) > 16384)
        goto malformed;
    const char *p = PyBytes_AS_STRING(program), *end = p + size;
    int nargs = (int)PyTuple_GET_SIZE(args);
    int nslots = read_op(p);
    if (nslots < nargs || nslots > nargs + 16384 || nslots - nargs > (size - 8) / 12)
        goto malformed;
    p += 4;
    double *slots = PyMem_Malloc(sizeof(double) * (size_t)nslots);
    if (!slots) return PyErr_NoMemory();
    PyObject *result = NULL;
    if (!load_inputs(args, slots)) goto done;

    for (int next = nargs; next < nslots; ++next) {
        if (end - p < 12) goto done;
        int32_t op = read_op(p), a = read_op(p + 4), b = read_op(p + 8);
        p += 12;
        double z = 0.;
        if (op == SUM) {
            if (a < 1 || a > (end - p) / 4 || b != 0) goto done;
            PyObject *terms = gather(p, a, nargs, next, slots);
            if (!terms) goto done;
            PyObject *total = PyObject_CallOneArg(fsum, terms);
            Py_DECREF(terms);
            if (!total) goto done;
            z = PyFloat_AsDouble(total);
            Py_DECREF(total);
            if (PyErr_Occurred()) goto done;
            p += 4 * a;
        } else {
            if (a < -nargs || b < -nargs || a >= next - nargs || b >= next - nargs)
                goto done;
            double x = slots[a + nargs], y = slots[b + nargs];
            switch (op) {
                case ADD: z = x + y; break;
                case SUB: z = x - y; break;
                case MUL: z = x * y; break;
                case DIV:
                    if (y == 0.) goto done;
                    z = x / y;
                    break;
                case MAXIMUM: z = x >= y ? x : y; break;
                case NEXT: z = nextafter(x, y); break;
                case ULP:
                    x = fabs(x);
                    z = x == DBL_MAX ? x - nextafter(x, 0.) : nextafter(x, INFINITY) - x;
                    break;
                case LT: if (!(x < y)) goto done; break;
                case LE: if (!(x <= y)) goto done; break;
                case GT: if (!(x > y)) goto done; break;
                case GE: if (!(x >= y)) goto done; break;
                case EQ: if (!(x == y)) goto done; break;
                case NE: if (!(x != y)) goto done; break;
                default: goto done;
            }
        }
        if (!isfinite(z) && z != -INFINITY) goto done;
        slots[next] = z;
    }
    if (p != end) result = gather(p, (int)((end - p) / 4), nargs, nslots, slots);
done:
    PyMem_Free(slots);
    if (!result && !PyErr_Occurred())
        PyErr_SetString(PyExc_ValueError, "invalid arithmetic dependency or changed service branch");
    return result;
malformed:
    PyErr_SetString(PyExc_ValueError, "invalid service program");
    return NULL;
}

/* Assemble the current outputs into the ordered private diagnostic schema.
 * No reference to any solved field survives in the layout. */
PyObject *midlayer_bind_diagnostics(PyObject *outputs, PyObject *constants, PyObject *layout, PyObject *allocate) {
    if (!PyTuple_CheckExact(outputs) || !PyTuple_CheckExact(constants) ||
        !PyTuple_CheckExact(layout) || !PyTuple_GET_SIZE(layout))
        goto malformed;
    Py_ssize_t out = PyTuple_GET_SIZE(outputs);
    Py_ssize_t base = out + PyTuple_GET_SIZE(constants);
    Py_ssize_t n = PyTuple_GET_SIZE(layout);
    PyObject *records = PyTuple_New(n);
    if (!records) return NULL;
    PyObject *fields = NULL, *item = NULL;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *row = PyTuple_GET_ITEM(layout, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 3) goto fail;
        PyObject *type = PyTuple_GET_ITEM(row, 0);
        PyObject *keys = PyTuple_GET_ITEM(row, 1);
        PyObject *slots = PyTuple_GET_ITEM(row, 2);
        if (!PyTuple_CheckExact(keys) || !PyTuple_CheckExact(slots)) goto fail;
        Py_ssize_t size = PyTuple_GET_SIZE(slots);
        int is_tuple = type == (PyObject *)&PyTuple_Type;
        if (!is_tuple && PyTuple_GET_SIZE(keys) != size) goto fail;
        fields = is_tuple ? PyTuple_New(size) : PyDict_New();
        if (!fields) goto fail;
        for (Py_ssize_t j = 0; j < size; ++j) {
            PyObject *slot = PyTuple_GET_ITEM(slots, j);
            if (!PyLong_CheckExact(slot)) goto fail;
            Py_ssize_t k = PyLong_AsSsize_t(slot);
            if (k < 0 || k >= base + i) goto fail;
            PyObject *value = k < out ? PyTuple_GET_ITEM(outputs, k) :
                (k < base ? PyTuple_GET_ITEM(constants, k - out) : PyTuple_GET_ITEM(records, k - base));
            if (is_tuple) PyTuple_SET_ITEM(fields, j, Py_NewRef(value));
            else if (PyDict_SetItem(fields, PyTuple_GET_ITEM(keys, j), value) < 0) goto fail;
        }
        if (is_tuple || type == (PyObject *)&PyDict_Type) {
            item = fields;
            fields = NULL;
        } else if (type == (PyObject *)&PyDictProxy_Type) {
            item = PyDictProxy_New(fields);
        } else {
            item = PyObject_CallOneArg(allocate, type);
            if (item && PyObject_GenericSetDict(item, fields, NULL) < 0) goto fail;
        }
        Py_CLEAR(fields);
        if (!item) goto fail;
        PyTuple_SET_ITEM(records, i, item);
        item = NULL;
    }
    item = Py_NewRef(PyTuple_GET_ITEM(records, n - 1));
    Py_DECREF(records);
    return item;
fail:
    Py_XDECREF(fields);
    Py_XDECREF(item);
    Py_DECREF(records);
    if (PyErr_Occurred()) return NULL;
malformed:
    PyErr_SetString(PyExc_ValueError, "invalid service diagnostic layout");
    return NULL;
}
