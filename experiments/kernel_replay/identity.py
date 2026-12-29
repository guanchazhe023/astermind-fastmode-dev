"""Identify the materialized dev export, with no dependency on a Git checkout."""

from hashlib import sha256
from pathlib import Path

REV = "8f3e0dcb44fe2b7f92a9d9f563b84b6c2242a30a"
TREE = "97936fc2dca1aa12bc138dfc39bdc719b80c62811336f4c5564a58a9411f47b0"


def fingerprint(root):
    root = Path(root)
    files = [
        p
        for d in ("src", "evaluation", "configs", "microbench", "launch_data")
        for p in (root / d).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    ]
    result = sha256()
    for path in sorted(files):
        result.update(path.relative_to(root).as_posix().encode("utf8") + b"\0")
        result.update(sha256(path.read_bytes()).digest())
    return len(files), result.hexdigest()


PP_TREE = "1a92e929c28a1b8eda0978ffb4bdd90ad3083dd5dadf2a1979c0d397ab72bbd7"


def check(root, *, allow_pp=False):
    n, digest = fingerprint(root)
    if allow_pp and (n, digest) == (3675, PP_TREE):
        return digest
    if (n, digest) != (3675, TREE):
        raise ValueError(f"SysPrism export does not match {REV} (3675 files, LFS resolved): {n} {digest}")
    return digest
