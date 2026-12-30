"""Load the pinned ProtoBridge schedule package without changing sys.path."""

from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import re
import subprocess
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
SUBMODULE_RELATIVE_PATH = "third_party/protobridge"
PROVENANCE_PATH = Path(__file__).with_name("PROVENANCE.md")


def pinned_upstream_identity() -> dict:
    """Keep the revision and every source digest in one provenance record."""
    text = PROVENANCE_PATH.read_text(encoding="utf-8")

    def field(label, pattern):
        values = re.findall(r"^- " + label + r": `(" + pattern + r")`$", text, re.M)
        if len(values) != 1:
            raise RuntimeError(f"PROVENANCE.md must pin exactly one {label}")
        return values[0]

    return {
        "commit": field("Upstream commit", "[0-9a-f]{40}"),
        "upstream_path": field("Upstream path", r"surrogate/__init__\.py"),
        "source_sha256": field("Source SHA256", "[0-9a-f]{64}"),
        "package_sha256": field("Package SHA256", "[0-9a-f]{64}"),
        "license_sha256": field("License SHA256", "[0-9a-f]{64}"),
        "theory_sha256": field("Theory source SHA256", "[0-9a-f]{64}"),
    }


def _fail_closed(reason: str) -> None:
    raise RuntimeError(
        f"ProtoBridge upstream surrogate is unavailable: {reason}. "
        "Run `git submodule update --init third_party/protobridge` from the "
        "repository root and verify the revision in PROVENANCE.md.")


def _root() -> Path:
    return REPOSITORY_ROOT / SUBMODULE_RELATIVE_PATH


def _digest(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        _fail_closed(f"expected a regular file at {path} in the submodule")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify(path: Path, expected: str) -> str:
    actual = _digest(path)
    if actual != expected:
        _fail_closed(f"{path} has SHA256 {actual}, expected {expected}")
    return actual


def upstream_file_sha256() -> str:
    """Check the public entry point and all its sibling Python modules."""
    pinned = pinned_upstream_identity()
    entry = _root() / pinned["upstream_path"]
    source = _verify(entry, pinned["source_sha256"])
    # A digest of __init__.py alone cannot detect a modified predictor.
    manifest = hashlib.sha256()
    for file in sorted(entry.parent.glob("*.py")):
        manifest.update(f"{_digest(file)}  {file.name}\n".encode())
    if manifest.hexdigest() != pinned["package_sha256"]:
        _fail_closed("schedule package SHA256 differs from PROVENANCE.md")
    return source


def submodule_checked_out_commit() -> str:
    """Resolve detached, symbolic and packed refs in the submodule itself."""
    if not (_root() / ".git").exists():
        _fail_closed("third_party/protobridge is not initialized as a git submodule")
    result = subprocess.run(
        ["git", "-C", str(_root()), "rev-parse", "--verify", "HEAD"],
        text=True, capture_output=True,
    )
    if result.returncode:
        _fail_closed("cannot resolve the submodule HEAD")
    return result.stdout.strip()


def verify_upstream_license() -> str:
    return _verify(_root() / "LICENSE", pinned_upstream_identity()["license_sha256"])


@lru_cache(maxsize=1)
def _import_schedule(entry: Path):
    # A private package name keeps relative imports bound to this checkout
    # even when the caller already has another package named surrogate.
    name = "_midlayer_protobridge_schedule"
    spec = importlib.util.spec_from_file_location(
        name, entry, submodule_search_locations=[str(entry.parent)])
    if spec is None or spec.loader is None:
        _fail_closed(f"cannot create an import spec for {entry}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def load_upstream_module():
    """Verify the linked code before loading the multi-domain schedule API."""
    pinned = pinned_upstream_identity()
    upstream_file_sha256()
    verify_upstream_license()
    if (_root() / ".git").exists() and submodule_checked_out_commit() != pinned["commit"]:
        _fail_closed("submodule HEAD differs from PROVENANCE.md")
    return _import_schedule(_root() / pinned["upstream_path"])


def load_upstream_module_and_verify_license():
    return load_upstream_module()
