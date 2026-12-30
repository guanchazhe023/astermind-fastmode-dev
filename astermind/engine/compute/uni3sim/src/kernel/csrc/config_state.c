/* Check Python-owned snapshot records via the public API, with GIL held.
 * Container identity and every dictionary key, iteration order and value
 * must match. No object addresses survive outside their owning tuples. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>

/* Accept only names that str.strip() leaves unchanged. All conversions,
 * subclasses and validation errors stay with the Python contract. */
static int normalized_name(PyObject *value) {
    if (!PyUnicode_CheckExact(value)) return 0;
#ifdef PyUnicode_IS_READY
    if (!PyUnicode_IS_READY(value)) return 0;
#endif
    Py_ssize_t n = PyUnicode_GET_LENGTH(value);
    return n && !Py_UNICODE_ISSPACE(PyUnicode_READ_CHAR(value, 0))
             && !Py_UNICODE_ISSPACE(PyUnicode_READ_CHAR(value, n - 1));
}

static PyObject *normalized_fields(PyObject *self, PyObject *items) {
    if (PyTuple_CheckExact(items)) {
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(items); ++i)
            if (!normalized_name(PyTuple_GET_ITEM(items, i))) Py_RETURN_FALSE;
        Py_RETURN_TRUE;
    }
    if (!PyDict_CheckExact(items)) Py_RETURN_FALSE;
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    while (PyDict_Next(items, &pos, &key, &value)) {
        if (!normalized_name(key) || !PyFloat_CheckExact(value)) Py_RETURN_FALSE;
        double seconds = PyFloat_AS_DOUBLE(value);
        if (!isfinite(seconds) || seconds < 0.) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

PyObject *midlayer_prediction_checker(PyObject *library) {
    static PyMethodDef method = {"normalized_fields", normalized_fields, METH_O, NULL};
    return PyCFunction_New(&method, library);
}

/* Project the current IDs in order. The caller supplies the padded shard
 * interval. Neither the IDs nor the local set survive this invocation.
 * Leave subclasses, arbitrary precision and errors to the Python contract. */
static PyObject *partition_rows(PyObject *self, PyObject *args) {
    PyObject *tokens, *size, *lo, *hi;
    if (!PyArg_UnpackTuple(args, "partition_rows", 4, 4, &tokens, &size, &lo, &hi)) return NULL;
    if (!PyTuple_CheckExact(tokens) || !PyLong_CheckExact(size) ||
            !PyLong_CheckExact(lo) || !PyLong_CheckExact(hi)) Py_RETURN_NONE;
    int overflow;
    long long vocab = PyLong_AsLongLongAndOverflow(size, &overflow);
    if (overflow || vocab <= 0) Py_RETURN_NONE;
    long long start = PyLong_AsLongLongAndOverflow(lo, &overflow);
    if (overflow || start < 0) Py_RETURN_NONE;
    long long end = PyLong_AsLongLongAndOverflow(hi, &overflow);
    if (overflow || end < start) Py_RETURN_NONE;
    PyObject *mask = PyTuple_New(PyTuple_GET_SIZE(tokens)), *seen = PySet_New(NULL), *result = NULL;
    if (!mask || !seen) goto done;
    Py_ssize_t count = 0;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(tokens); ++i) {
        PyObject *item = PyTuple_GET_ITEM(tokens, i);
        if (!PyLong_CheckExact(item)) goto done;
        long long id = PyLong_AsLongLongAndOverflow(item, &overflow);
        if (overflow || id < 0 || id >= vocab) goto done;
        int owned = start <= id && id < end;
        if (owned && PySet_Add(seen, item) < 0) goto done;
        count += owned;
        PyTuple_SET_ITEM(mask, i, Py_NewRef(owned ? Py_True : Py_False));
    }
    result = Py_BuildValue("(Onn)", mask, count, PySet_GET_SIZE(seen));
done:
    Py_XDECREF(mask);
    Py_XDECREF(seen);
    if (!result && !PyErr_Occurred()) Py_RETURN_NONE;
    return result;
}

PyObject *midlayer_partition_rows(PyObject *library) {
    static PyMethodDef method = {"partition_rows", partition_rows, METH_VARARGS, NULL};
    return PyCFunction_New(&method, library);
}

static int config_matches(PyObject *records, PyObject *dict_name) {
    if (!PyTuple_CheckExact(records)) return 0;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(records); ++i) {
        PyObject *row = PyTuple_GET_ITEM(records, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 3) return 0;
        PyObject *obj = PyTuple_GET_ITEM(row, 0);
        PyObject *keys = PyTuple_GET_ITEM(row, 1);
        PyObject *vals = PyTuple_GET_ITEM(row, 2);
        if (PyDict_CheckExact(obj)) {
            if (!PyTuple_CheckExact(keys) || !PyTuple_CheckExact(vals)) return 0;
            Py_ssize_t n = PyTuple_GET_SIZE(keys);
            if (PyTuple_GET_SIZE(vals) != n || PyDict_Size(obj) != n) return 0;
            Py_ssize_t pos = 0;
            PyObject *k, *v;
            for (Py_ssize_t j = 0; j < n; ++j) {
                if (!PyDict_Next(obj, &pos, &k, &v) ||
                    k != PyTuple_GET_ITEM(keys, j) || v != PyTuple_GET_ITEM(vals, j)) return 0;
            }
        } else if (PyList_CheckExact(obj)) {
            if (!PyTuple_CheckExact(vals) || PyList_GET_SIZE(obj) != PyTuple_GET_SIZE(vals)) return 0;
            for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(vals); ++j)
                if (PyList_GET_ITEM(obj, j) != PyTuple_GET_ITEM(vals, j)) return 0;
        } else {
            if ((PyObject *)Py_TYPE(obj) != keys) return 0;
            PyObject *dict = PyObject_GetAttr(obj, dict_name);
            if (dict == NULL) return -1;
            int same = dict == vals;
            Py_DECREF(dict);
            if (!same) return 0;
        }
    }
    return 1;
}

static PyObject *check_records(PyObject *context, PyObject *records) {
    int status = config_matches(records, PyTuple_GET_ITEM(context, 1));
    if (status < 0) return NULL;
    return PyLong_FromLong(status);
}

PyObject *midlayer_config_checker(PyObject *library) {
    static PyMethodDef method = {"check_records", check_records, METH_O, NULL};
    /* Retain the library and attribute name. Always read the live dictionary. */
    PyObject *context = Py_BuildValue("(ON)", library, PyUnicode_InternFromString("__dict__"));
    if (context == NULL) return NULL;
    PyObject *checker = PyCFunction_New(&method, context);
    Py_DECREF(context);
    return checker;
}
