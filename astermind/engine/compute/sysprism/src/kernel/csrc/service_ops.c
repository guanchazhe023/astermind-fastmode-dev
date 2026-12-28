/* Evaluate a bounded scalar program. Indices -nargs..-1 denote inputs,
 * nonnegative indices denote earlier operations. No computed value survives
 * this call. The Python caller holds the GIL for field reads and math.fsum. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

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
