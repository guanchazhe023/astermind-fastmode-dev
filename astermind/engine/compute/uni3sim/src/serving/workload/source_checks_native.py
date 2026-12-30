"""Optional CPython identity and slot checks for Serving."""

import ctypes
from functools import lru_cache
import hashlib
from importlib.machinery import EXTENSION_SUFFIXES
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import warnings


def _artifact(directory):
    source = Path(__file__).resolve().with_suffix(".c")
    root = source.parents[3] / "build" if directory is None else Path(directory)
    # Concurrent first lookups can see a partially initialized sysconfig table.
    tag = EXTENSION_SUFFIXES[0].removeprefix(".").removesuffix(".so")
    abi = tag + "-" + hashlib.sha256(source.read_bytes()).hexdigest()
    return source, abi, root / f"source_checks-{abi}.so"


def _compiler():
    return os.environ["CC"] if "CC" in os.environ else "cc"


def _compile(source, abi, output):
    subprocess.run((_compiler(), "-O3", "-std=c99", "-shared", "-fPIC",
        "-I", sysconfig.get_path("include"), f'-DMIDLAYER_SOURCE_CHECKS_ABI="{abi}"',
        str(source), "-o", str(output)), check=True)


def build_source_checks(directory=None):
    """Compile once for the simulation interpreter before starting workers."""
    source, abi, path = _artifact(directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        output = Path(temp) / path.name
        _compile(source, abi, output)
        output.replace(path)
    source_checks.cache_clear()
    return path


@lru_cache(maxsize=1)
def source_checks(directory=None):
    """Load a prebuild or compile the comparison loops for this process only."""
    source, abi, path = _artifact(directory)
    if path.exists():
        library = ctypes.PyDLL(str(path))
    elif directory is not None:
        # Explicit directories are probes for a prebuilt artifact.
        return None
    elif (sys.implementation.name != "cpython" or shutil.which(_compiler()) is None
            or not (Path(sysconfig.get_path("include")) / "Python.h").is_file()):
        warnings.warn("Native source checks unavailable, using full Python validation",
                      RuntimeWarning, stacklevel=2)
        return None
    else:
        # Cache the library only. Every bind still compares the live functions,
        # including mutable keyword defaults, against the recorded source.
        with tempfile.TemporaryDirectory(prefix="midlayer-source-checks-") as temp:
            output = Path(temp) / path.name
            _compile(source, abi, output)
            library = ctypes.PyDLL(str(output))
    library.midlayer_source_checks_abi.restype = ctypes.c_char_p
    if library.midlayer_source_checks_abi() != abi.encode("ascii"):
        raise RuntimeError("symbolic source checker ABI or source mismatch")
    library.midlayer_int_tuple_checker.argtypes = ()
    library.midlayer_int_tuple_checker.restype = ctypes.py_object
    library.int_tuple = library.midlayer_int_tuple_checker()
    library.midlayer_scalar_fields_checker.argtypes = ()
    library.midlayer_scalar_fields_checker.restype = ctypes.py_object
    library.scalar_fields = library.midlayer_scalar_fields_checker()
    library.midlayer_prefix_checker.argtypes = ()
    library.midlayer_prefix_checker.restype = ctypes.py_object
    library.same_prefix = library.midlayer_prefix_checker()
    library.midlayer_uniform_labels.argtypes = ()
    library.midlayer_uniform_labels.restype = ctypes.py_object
    library.uniform_labels = library.midlayer_uniform_labels()
    library.midlayer_slot_checker.argtypes = ()
    library.midlayer_slot_checker.restype = ctypes.py_object
    library.same_slots = library.midlayer_slot_checker()
    library.midlayer_positive_slot_checker.argtypes = ()
    library.midlayer_positive_slot_checker.restype = ctypes.py_object
    library.positive_slots = library.midlayer_positive_slot_checker()
    library.midlayer_ordered_bindings.argtypes = (ctypes.py_object, ctypes.py_object)
    library.midlayer_record_fields.argtypes = (ctypes.py_object, ctypes.py_object, ctypes.py_object)
    library.midlayer_record_checker.argtypes = library.midlayer_record_fields.argtypes
    library.midlayer_record_checker.restype = ctypes.py_object
    library.midlayer_class_bindings.argtypes = (ctypes.py_object,)
    library.midlayer_class_versions.argtypes = (ctypes.py_object,)
    library.midlayer_class_versions.restype = ctypes.py_object
    library.midlayer_function_bindings.argtypes = (ctypes.py_object,)
    library.midlayer_named_functions.argtypes = (ctypes.py_object, ctypes.py_object)
    return library


def _integer_elements(values):
    """Check every current element, preserving custom tuple iteration."""
    if type(values) is tuple:
        checks = source_checks()
        if checks is not None:
            return checks.int_tuple(values)
    return all(type(value) is int for value in values)
