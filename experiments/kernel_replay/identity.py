"""Identify the materialized dev export, with no dependency on a Git checkout."""

from hashlib import sha256
from pathlib import Path

REV = "5a4509d4a615e45bf2a30e1884607a5614ed8cd3"
TREE = "631c7b6317e7c29573ad34c579ff27a2a1b468d4b41325576883b06ee8dd02f5"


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


def check(root):
    n, digest = fingerprint(root)
    if (n, digest) != (3712, TREE):
        raise ValueError(f"SysPrism export does not match {REV} (3712 files, LFS resolved): {n} {digest}")
    return digest
