/* Exact built-in values and direct slot reads only. The Python owner keeps
 * inputs alive, holds the GIL and validates unfamiliar bindings itself. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

const char *midlayer_source_checks_abi(void) {
    return MIDLAYER_SOURCE_CHECKS_ABI;
}

/* Request length and index vectors need exact types, even when a boolean
 * or an int subclass would compare equal to the current integer. */
static PyObject *int_tuple(PyObject *self, PyObject *items) {
    if (!PyTuple_CheckExact(items)) Py_RETURN_FALSE;
    Py_ssize_t n = PyTuple_GET_SIZE(items);
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (!PyLong_CheckExact(PyTuple_GET_ITEM(items, i))) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

PyObject *midlayer_int_tuple_checker(void) {
    static PyMethodDef method = {"int_tuple", int_tuple, METH_O, NULL};
    return PyCFunction_New(&method, NULL);
}

/* Bound C stack usage independently of the interpreter's recursion limit.
 * Unfamiliar or deeper records get the full Python check from the root. */
static int scalar_items(PyObject *items, unsigned depth) {
    if (!depth || !PyTuple_CheckExact(items)) return 0;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(items); ++i) {
        PyObject *item = PyTuple_GET_ITEM(items, i);
        if (PyLong_CheckExact(item) || PyUnicode_CheckExact(item) ||
                PyFloat_CheckExact(item) || PyBytes_CheckExact(item) ||
                PyBool_Check(item) || item == Py_None) continue;
        if (!scalar_items(item, depth - 1)) return 0;
    }
    return 1;
}

static PyObject *scalar_fields(PyObject *self, PyObject *items) {
    return PyBool_FromLong(scalar_items(items, 8));
}

PyObject *midlayer_scalar_fields_checker(void) {
    static PyMethodDef method = {"scalar_fields", scalar_fields, METH_O, NULL};
    return PyCFunction_New(&method, NULL);
}

/* The live sequence may have grown since the immutable snapshot. If a
 * continuation is supplied, also check every live item beyond the snapshot. */
static PyObject *same_prefix(PyObject *self, PyObject *args) {
    PyObject *current, *recorded, *continuation = NULL;
    if (!PyArg_UnpackTuple(args, "same_prefix", 2, 3, &current, &recorded, &continuation)) return NULL;
    if ((!PyList_CheckExact(current) && !PyTuple_CheckExact(current)) ||
            !PyTuple_CheckExact(recorded)) Py_RETURN_FALSE;
    Py_ssize_t n = PyTuple_GET_SIZE(recorded);
    if (PySequence_Fast_GET_SIZE(current) < n) Py_RETURN_FALSE;
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (PySequence_Fast_GET_ITEM(current, i) != PyTuple_GET_ITEM(recorded, i)) Py_RETURN_FALSE;
    }
    if (continuation) {
        Py_ssize_t extra = PySequence_Fast_GET_SIZE(current) - n;
        if (!PyTuple_CheckExact(continuation) || extra > PyTuple_GET_SIZE(continuation)) Py_RETURN_FALSE;
        for (Py_ssize_t i = 0; i < extra; ++i) {
            if (PySequence_Fast_GET_ITEM(current, n + i) != PyTuple_GET_ITEM(continuation, i)) Py_RETURN_FALSE;
        }
    }
    Py_RETURN_TRUE;
}

/* Build once so small rows need no per-call ctypes argument conversion. */
PyObject *midlayer_prefix_checker(void) {
    static PyMethodDef method = {"same_prefix", same_prefix, METH_VARARGS, NULL};
    return PyCFunction_New(&method, NULL);
}

int midlayer_ordered_bindings(PyObject *current, PyObject *recorded) {
    if (!PyDict_CheckExact(current) || !PyDict_CheckExact(recorded) ||
            PyDict_Size(current) != PyDict_Size(recorded)) return 0;
    Py_ssize_t p = 0, q = 0;
    PyObject *key, *value, *old_key, *old_value;
    while (PyDict_Next(current, &p, &key, &value)) {
        if (!PyDict_Next(recorded, &q, &old_key, &old_value) ||
                key != old_key || value != old_value) return 0;
    }
    return 1;
}

static PyObject *type_namespace(PyTypeObject *cls) {
#if PY_VERSION_HEX >= 0x030C0000
    return PyType_GetDict(cls);
#else
    return cls->tp_dict;
#endif
}

/* Rows are (object, field_0, ...). Prove identity of every live field,
 * including the last one. Unusual lookup semantics stay with Python. */
static int record_fields(PyObject *rows, PyObject *owner, PyObject *fields,
                         char *capture, const char *previous) {
    if (!PyTuple_CheckExact(rows) || !PyType_CheckExact(owner) || !PyTuple_CheckExact(fields)) return 0;
    PyTypeObject *cls = (PyTypeObject *)owner;
    if (cls->tp_base != &PyBaseObject_Type || !cls->tp_dictoffset ||
            cls->tp_getattro != PyObject_GenericGetAttr) return 0;
    PyObject *ns = type_namespace(cls);
    if (!ns || !PyDict_CheckExact(ns)) return 0;
    Py_ssize_t pos = 0;
    PyObject *key, *value;
    while (PyDict_Next(ns, &pos, &key, NULL))
        if (!PyUnicode_CheckExact(key)) return 0;
    Py_ssize_t width = PyTuple_GET_SIZE(fields);
    for (Py_ssize_t j = 0; j < width; ++j) {
        PyObject *name = PyTuple_GET_ITEM(fields, j);
        if (!PyUnicode_CheckExact(name)) return 0;
        PyObject *attr = PyDict_GetItemWithError(ns, name);
        if (PyErr_Occurred() || (attr && Py_TYPE(attr)->tp_descr_get)) return 0;
    }
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(rows); ++i) {
        PyObject *row = PyTuple_GET_ITEM(rows, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != width + 1) return 0;
        PyObject *obj = PyTuple_GET_ITEM(row, 0);
        if (Py_TYPE(obj) != cls) return 0;
        PyObject *dict = PyObject_GenericGetDict(obj, NULL);
        if (!dict) return 0;
        int same = PyDict_CheckExact(dict);
#if PY_VERSION_HEX < 0x030C0000
        /* PEP 509 covers the bindings in this exact instance dictionary.
         * Class lookup and the live object's type are checked on every pass.
         * A changed row must still pass the full field comparison below. */
        if (same && (capture || previous)) {
            uint64_t version = ((PyDictObject *)dict)->ma_version_tag;
            if (capture) memcpy(capture + i * sizeof(version), &version, sizeof(version));
            if (previous && version && !memcmp(previous + i * sizeof(version), &version, sizeof(version))) {
                Py_DECREF(dict);
                continue;
            }
        }
#endif
        /* The dataclass writes its fields in declaration order. Later
         * annotations can add keys but cannot supply alternate lookups. */
        pos = 0;
        for (Py_ssize_t j = 0; same && j < width; ++j) {
            same = PyDict_Next(dict, &pos, &key, &value) && key == PyTuple_GET_ITEM(fields, j)
                   && value == PyTuple_GET_ITEM(row, j + 1);
        }
        while (same && PyDict_Next(dict, &pos, &key, NULL))
            same = PyUnicode_CheckExact(key);
        Py_DECREF(dict);
        if (!same) return 0;
    }
    return 1;
}

int midlayer_record_fields(PyObject *rows, PyObject *owner, PyObject *fields) {
    return record_fields(rows, owner, fields, NULL, NULL);
}

#if PY_VERSION_HEX < 0x030C0000
static PyObject *same_records(PyObject *binding, PyObject *args) {
    PyObject *rows, *owner, *fields;
    if (!PyArg_UnpackTuple(args, "same_records", 3, 3, &rows, &owner, &fields)) return NULL;
    if (rows != PyTuple_GET_ITEM(binding, 0) || owner != PyTuple_GET_ITEM(binding, 1)
            || fields != PyTuple_GET_ITEM(binding, 2)) Py_RETURN_FALSE;
    int same = record_fields(rows, owner, fields, NULL, PyBytes_AS_STRING(PyTuple_GET_ITEM(binding, 3)));
    if (PyErr_Occurred()) return NULL;
    return PyBool_FromLong(same);
}
#endif

/* Bind the versions to the exact immutable rows proved in this pass. They
 * cannot be applied to another record, field projection or interpreter. */
PyObject *midlayer_record_checker(PyObject *rows, PyObject *owner, PyObject *fields) {
#if PY_VERSION_HEX < 0x030C0000
    if (!PyTuple_CheckExact(rows) || PyTuple_GET_SIZE(rows) > PY_SSIZE_T_MAX / (Py_ssize_t)sizeof(uint64_t))
        Py_RETURN_NONE;
    PyObject *versions = PyBytes_FromStringAndSize(NULL, PyTuple_GET_SIZE(rows) * sizeof(uint64_t));
    if (!versions) return NULL;
    int verified = record_fields(rows, owner, fields, PyBytes_AS_STRING(versions), NULL);
    PyObject *binding = verified ? PyTuple_Pack(4, rows, owner, fields, versions) : NULL;
    Py_DECREF(versions);
    if (PyErr_Occurred()) return NULL;
    if (binding) {
        static PyMethodDef method = {"same_records", same_records, METH_VARARGS, NULL};
        PyObject *checker = PyCFunction_New(&method, binding);
        Py_DECREF(binding);
        return checker;
    }
#endif
    Py_RETURN_NONE;
}

/* Only ordinary instance fields qualify. Compare immutable values by
 * identity, and check the current length and type of each empty list.
 * With an index, the input is the ordered keys of the rows to read. */
static PyObject *uniform_labels(PyObject *self, PyObject *args) {
    PyObject *rows, *owner, *label, *fields, *index = NULL;
    if (!PyArg_UnpackTuple(args, "uniform_labels", 4, 5, &rows, &owner, &label, &fields, &index)) return NULL;
    if (!PyTuple_CheckExact(rows) || !PyType_CheckExact(owner) ||
            !PyUnicode_CheckExact(label) || !PyTuple_CheckExact(fields)) Py_RETURN_NONE;
    PyTypeObject *cls = (PyTypeObject *)owner;
    if (cls->tp_base != &PyBaseObject_Type || !cls->tp_dictoffset ||
            cls->tp_getattro != PyObject_GenericGetAttr) Py_RETURN_NONE;
    PyObject *ns = type_namespace(cls), *names = NULL, *dict = NULL;
    Py_ssize_t count = PyTuple_GET_SIZE(rows), width = PyTuple_GET_SIZE(fields);
    if (PyDict_GetItemWithError(ns, label) || PyErr_Occurred()) goto miss;
    for (Py_ssize_t j = 0; j < width; ++j) {
        PyObject *pair = PyTuple_GET_ITEM(fields, j);
        if (!PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2 ||
                !PyUnicode_CheckExact(PyTuple_GET_ITEM(pair, 0)) ||
                PyDict_GetItemWithError(ns, PyTuple_GET_ITEM(pair, 0)) || PyErr_Occurred()) goto miss;
    }
    names = PyTuple_New(count);
    if (!names) return NULL;
    if (index) {
        /* Exclude custom hash and equality even on unselected keys. */
        if (!PyDict_CheckExact(index)) goto miss;
        Py_ssize_t pos = 0;
        PyObject *key;
        while (PyDict_Next(index, &pos, &key, NULL)) {
            if (!PyUnicode_CheckExact(key)) goto miss;
        }
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *row = PyTuple_GET_ITEM(rows, i);
        if (index) {
            if (!PyUnicode_CheckExact(row)) goto miss;
            row = PyDict_GetItemWithError(index, row);
            if (!row) goto miss;
        }
        if (Py_TYPE(row) != cls) goto miss;
        dict = PyObject_GenericGetDict(row, NULL);
        if (!dict || !PyDict_CheckExact(dict)) goto miss;
        for (Py_ssize_t j = 0; j < width; ++j) {
            PyObject *pair = PyTuple_GET_ITEM(fields, j);
            PyObject *value = PyDict_GetItemWithError(dict, PyTuple_GET_ITEM(pair, 0));
            PyObject *expected = PyTuple_GET_ITEM(pair, 1);
            if (!value) goto miss;
            if (PyList_CheckExact(expected)) {
                if (PyList_GET_SIZE(expected) || !PyList_CheckExact(value) || PyList_GET_SIZE(value)) goto miss;
            } else if (value != expected) goto miss;
        }
        PyObject *key = PyDict_GetItemWithError(dict, label);
        if (!key || !PyUnicode_CheckExact(key) || PyUnicode_GetLength(key) <= 0) goto miss;
        Py_INCREF(key);
        PyTuple_SET_ITEM(names, i, key);
        Py_CLEAR(dict);
    }
    return names;
miss:
    Py_XDECREF(dict);
    Py_XDECREF(names);
    if (PyErr_Occurred()) return NULL;
    Py_RETURN_NONE;
}

PyObject *midlayer_uniform_labels(void) {
    static PyMethodDef method = {"uniform_labels", uniform_labels, METH_VARARGS, NULL};
    return PyCFunction_New(&method, NULL);
}

static int current_slot(PyObject *slot) {
    if (Py_TYPE(slot) != &PyMemberDescr_Type) return 0;
    PyTypeObject *owner = PyDescr_TYPE(slot);
    return owner->tp_getattro == PyObject_GenericGetAttr &&
        PyDict_GetItemWithError(type_namespace(owner), PyDescr_NAME(slot)) == slot;
}

/* Compare each current slot through its actual descriptor, without making
 * a temporary list of values. Custom lookup and subclasses need Python. */
static PyObject *same_slots(PyObject *self, PyObject *args) {
    PyObject *current, *known, *slot;
    if (!PyArg_UnpackTuple(args, "same_slots", 3, 3, &current, &known, &slot)) return NULL;
    if (!PyList_CheckExact(current) || !PyTuple_CheckExact(known)) Py_RETURN_FALSE;
    Py_ssize_t n = PyTuple_GET_SIZE(known);
    if (PyList_GET_SIZE(current) != n) Py_RETURN_FALSE;
    if (!current_slot(slot)) {
        if (PyErr_Occurred()) return NULL;
        Py_RETURN_FALSE;
    }
    PyTypeObject *owner = PyDescr_TYPE(slot);
    descrgetfunc read = Py_TYPE(slot)->tp_descr_get;
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject *item = PyList_GET_ITEM(current, i);
        if (Py_TYPE(item) != owner) Py_RETURN_FALSE;
        PyObject *value = read(slot, item, (PyObject *)owner);
        if (!value) return NULL;
        int same = value == PyTuple_GET_ITEM(known, i);
        Py_DECREF(value);
        if (!same || PyList_GET_SIZE(current) != n) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

PyObject *midlayer_slot_checker(void) {
    static PyMethodDef method = {"same_slots", same_slots, METH_VARARGS, NULL};
    return PyCFunction_New(&method, NULL);
}

/* Verify a positive integer at each selected index. An unsupported index
 * or value returns false so the caller keeps its normal lookup and errors. */
static PyObject *positive_slots(PyObject *self, PyObject *args) {
    PyObject *items, *indices, *slot;
    if (!PyArg_UnpackTuple(args, "positive_slots", 3, 3, &items, &indices, &slot)) return NULL;
    if (!PyList_CheckExact(items) ||
            (!PyList_CheckExact(indices) && !PyTuple_CheckExact(indices))) Py_RETURN_FALSE;
    if (!current_slot(slot)) {
        if (PyErr_Occurred()) return NULL;
        Py_RETURN_FALSE;
    }
    PyTypeObject *owner = PyDescr_TYPE(slot);
    descrgetfunc read = Py_TYPE(slot)->tp_descr_get;
    Py_ssize_t count = PySequence_Fast_GET_SIZE(indices);
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *key = PySequence_Fast_GET_ITEM(indices, i);
        if (!PyLong_CheckExact(key)) Py_RETURN_FALSE;
        int overflow;
        long index = PyLong_AsLongAndOverflow(key, &overflow);
        if (overflow || index < 0 || index >= PyList_GET_SIZE(items)) Py_RETURN_FALSE;
        PyObject *item = PyList_GET_ITEM(items, index);
        if (Py_TYPE(item) != owner) Py_RETURN_FALSE;
        PyObject *value = read(slot, item, (PyObject *)owner);
        if (!value) return NULL;
        int positive = PyLong_CheckExact(value) && PyLong_AsLongAndOverflow(value, &overflow) > 0;
        Py_DECREF(value);
        if (!positive || PySequence_Fast_GET_SIZE(indices) != count) Py_RETURN_FALSE;
    }
    Py_RETURN_TRUE;
}

PyObject *midlayer_positive_slot_checker(void) {
    static PyMethodDef method = {"positive_slots", positive_slots, METH_VARARGS, NULL};
    return PyCFunction_New(&method, NULL);
}

/* Restoring a deleted class attribute can change insertion order. Check
 * reordered entries by identity only, without running user hash/equality. */
static int class_members(PyObject *live, PyObject *old, int allow_slots) {
    Py_ssize_t extra = PyDict_Size(live) - PyDict_Size(old);
    if (extra != 0 && !(extra == 1 && allow_slots)) return 0;
    Py_ssize_t p = 0, q = 0;
    PyObject *key, *value, *old_key, *old_value;
    while (PyDict_Next(live, &p, &key, &value)) {
        if (extra && PyUnicode_CheckExact(key) &&
                PyUnicode_GET_LENGTH(key) == sizeof("__slotnames__") - 1 &&
                PyUnicode_CompareWithASCIIString(key, "__slotnames__") == 0) {
            if (!PyList_CheckExact(value) || PyList_GET_SIZE(value) != 0) return 0;
            extra = 0;
            continue;
        }
        if (!PyDict_Next(old, &q, &old_key, &old_value) || key != old_key) {
            q = 0;
            do {
                if (!PyDict_Next(old, &q, &old_key, &old_value)) return 0;
            } while (key != old_key);
        }
        if (value != old_value) return 0;
    }
    return extra == 0;
}

/* The Python verifier is authoritative for custom metaclasses and changed
 * members. Do not use type version tags: mutable defaults still need checks. */
int midlayer_class_bindings(PyObject *records) {
    if (!PyTuple_CheckExact(records)) return 0;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(records); ++i) {
        PyObject *row = PyTuple_GET_ITEM(records, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 4) return 0;
        PyObject *obj = PyTuple_GET_ITEM(row, 0);
        if (!PyType_Check(obj)) return 0;
        PyTypeObject *meta = Py_TYPE(obj);
        if (meta != &PyType_Type) {
            PyObject *ns = type_namespace(meta);
            if (meta->tp_getattro != PyType_Type.tp_getattro || !meta->tp_bases ||
                    PyTuple_GET_SIZE(meta->tp_bases) != 1 || meta->tp_base != &PyType_Type ||
                    !ns || PyDict_GetItemString(ns, "__dict__") ||
                    PyDict_GetItemString(ns, "__bases__")) return 0;
        }
        PyTypeObject *cls = (PyTypeObject *)obj;
        if (cls->tp_bases != PyTuple_GET_ITEM(row, 1)) return 0;
        PyObject *live = type_namespace(cls), *old = PyTuple_GET_ITEM(row, 2);
        if (!live || !PyDict_CheckExact(live) || !PyDict_CheckExact(old)) return 0;
        if (!class_members(live, old, PyTuple_GET_ITEM(row, 3) == Py_True)) return 0;
    }
    return 1;
}

/* A dictionary version only covers its key/value identities. Check bases
 * on every read. Extra pickle metadata has mutable contents, so leave
 * those individual classes to the complete member walk. PEP 509 applies through 3.11. */
PyObject *midlayer_class_versions(PyObject *records) {
#if PY_VERSION_HEX < 0x030C0000
    if (!PyTuple_CheckExact(records)) Py_RETURN_NONE;
    Py_ssize_t count = PyTuple_GET_SIZE(records);
    const Py_ssize_t width = 2 * sizeof(uint64_t);
    if (count > PY_SSIZE_T_MAX / width) Py_RETURN_NONE;
    PyObject *versions = PyBytes_FromStringAndSize(NULL, width * count);
    if (!versions) return NULL;
    char *out = PyBytes_AS_STRING(versions);
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *row = PyTuple_GET_ITEM(records, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != 4) goto unverified;
        PyObject *obj = PyTuple_GET_ITEM(row, 0);
        if (!PyType_CheckExact(obj)) goto unverified;
        PyTypeObject *cls = (PyTypeObject *)obj;
        if (cls->tp_bases != PyTuple_GET_ITEM(row, 1)) goto unverified;
        PyObject *live = type_namespace(cls), *old = PyTuple_GET_ITEM(row, 2);
        if (!live || !PyDict_CheckExact(live) || !PyDict_CheckExact(old) ||
                (PyDict_GET_SIZE(live) != PyDict_GET_SIZE(old) &&
                 !class_members(live, old, PyTuple_GET_ITEM(row, 3) == Py_True))) goto unverified;
        uint64_t pair[] = {((PyDictObject *)live)->ma_version_tag,
                           ((PyDictObject *)old)->ma_version_tag};
        if (!pair[0] || !pair[1]) goto unverified;
        memcpy(out + width*i, pair, sizeof(pair));
    }
    return versions;
unverified:
    Py_DECREF(versions);
#endif
    Py_RETURN_NONE;
}

static int function_bindings(PyObject *records, PyObject *namespace) {
    if (!PyTuple_CheckExact(records)) return 0;
    const int start = namespace != NULL;
    for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(records); ++i) {
        PyObject *row = PyTuple_GET_ITEM(records, i);
        if (!PyTuple_CheckExact(row) || PyTuple_GET_SIZE(row) != start + 4) return 0;
        PyObject *fn = PyTuple_GET_ITEM(row, start);
        if (namespace) {
            PyObject *name = PyTuple_GET_ITEM(row, 0);
            if (!PyUnicode_CheckExact(name) || PyDict_GetItemWithError(namespace, name) != fn) return 0;
        }
        if (!PyFunction_Check(fn) || PyFunction_GET_CODE(fn) != PyTuple_GET_ITEM(row, start + 1)) return 0;
        PyObject *defaults = PyFunction_GET_DEFAULTS(fn);
        if ((defaults ? defaults : Py_None) != PyTuple_GET_ITEM(row, start + 2)) return 0;
        PyObject *kwargs = PyFunction_GET_KW_DEFAULTS(fn);
        PyObject *old = PyTuple_GET_ITEM(row, start + 3);
        if ((kwargs ? kwargs : Py_None) != old &&
                (!kwargs || !midlayer_ordered_bindings(kwargs, old))) return 0;
    }
    return 1;
}

int midlayer_function_bindings(PyObject *records) {
    return function_bindings(records, NULL);
}

int midlayer_named_functions(PyObject *namespace, PyObject *records) {
    return PyDict_CheckExact(namespace) && function_bindings(records, namespace);
}
