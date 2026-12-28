"""Native arithmetic helpers, optionally built once for all simulations."""

import ctypes
from functools import lru_cache
import hashlib
from importlib.machinery import EXTENSION_SUFFIXES
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile


_HELPERS = {"maxplus": False, "fa3_sharing": False, "config_state": True, "service_ops": True}
_FLAGS = ("-O3", "-std=c99", "-ffp-contract=off", "-shared", "-fPIC")


def _artifact(name, directory):
    source = Path(__file__).resolve().parent / "csrc" / (name + ".c")
    root = source.parents[3] / "build" if directory is None else Path(directory)
    content = source.read_bytes()
    digest = hashlib.sha256(content + repr((_FLAGS, _HELPERS[name])).encode("ascii")).hexdigest()
    abi = digest + EXTENSION_SUFFIXES[0]
    return content, abi, root / f"{name}-{abi}"


def _compile(content, abi, output, python_api):
    compiler = os.environ["CC"] if "CC" in os.environ else "cc"
    headers = ("-I" + sysconfig.get_path("include"),) if python_api else ()
    stamp = f'\nconst char *midlayer_numeric_abi(void) {{ return "{abi}"; }}\n'
    subprocess.run((compiler, *_FLAGS, *headers, "-x", "c", "-", "-o", str(output)),
                   input=content + stamp.encode("ascii"), check=True)


def build_numeric_helpers(directory=None):
    """Publish each complete library atomically in the local build directory."""
    outputs = []
    for name, python_api in _HELPERS.items():
        content, abi, path = _artifact(name, directory)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            output = Path(tmp) / path.name
            _compile(content, abi, output, python_api)
            output.replace(path)
        outputs.append(path)
    _library.cache_clear()
    return tuple(outputs)


@lru_cache(maxsize=len(_HELPERS))
def _library(name, *, python_api=False, directory=None):
    if _HELPERS[name] is not python_api:
        raise ValueError("numeric helper requested with the wrong Python API")
    content, abi, path = _artifact(name, directory)
    # Functions inspecting Python objects must hold the GIL.
    loader = ctypes.PyDLL if python_api else ctypes.CDLL
    if path.exists():
        library = loader(str(path))
    else:
        with tempfile.TemporaryDirectory(prefix="midlayer-kernel-") as tmp:
            path = Path(tmp) / path.name
            _compile(content, abi, path, python_api)
            library = loader(str(path))
    library.midlayer_numeric_abi.restype = ctypes.c_char_p
    if library.midlayer_numeric_abi() != abi.encode("ascii"):
        raise RuntimeError("numeric helper ABI or source mismatch")
    return library
