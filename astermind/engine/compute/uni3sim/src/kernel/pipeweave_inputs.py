"""Validate the explicit PipeWeave baseline before loading external code."""

import hashlib
from pathlib import Path
import subprocess


# The comparison checkout patches aggregator.py to use A100 tile configurations
# on devices without training rows. Its HEAD alone cannot identify the code.
PIPEWEAVE_COMMIT = "1386013f63f9f8dcf604469b29c9e9482bfd0ce3"
PIPEWEAVE_SOURCE_SHA256 = "66ac6a6ecda4d3fb6efa73753bdad8ad545c5a8ae19577a85e33d963850ca99d"
_GEMM_DATA_SHA256 = "b69f3defe39328342907601ffa1e2e6a8e0602547e56c3546ce481141e7bb39a"
_MODEL_SHA256 = {
    "mlp_models": "e63b3bd0e1483df3046e10872ba03f7e19a3a5531714f77ce607ee317b652e9e",
    "mlp_models_c500": "e2c471e4e6548326a8751701f40e13c94266ae094de25e54a363d7bc6a3ca90d",
    "mlp_models_910b": "9e442448d5d999a6e02b4e22912def1a159ce5e6265a75261fd8549f59bf8f6b",
}


def _file_digest(path: Path) -> bytes:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def _snapshot_digest(root: Path, files) -> str:
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(_file_digest(path))
    return digest.hexdigest()


def verify_pipeweave_inputs(root: Path, model_directory: str) -> None:
    """Check the external baseline once at predictor load, before importing it."""
    if not (root / ".git").exists():
        raise FileNotFoundError(f"PipeWeave requires a checkout at {root}")
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != PIPEWEAVE_COMMIT:
        raise ValueError(f"PipeWeave requires commit {PIPEWEAVE_COMMIT}, found {commit}")
    sources = [root / "aggregator.py", root / "mlp_model.py",
               *(root / "analytical_model").glob("*.py")]
    if _snapshot_digest(root, sources) != PIPEWEAVE_SOURCE_SHA256:
        raise ValueError("PipeWeave source differs from the pinned comparison checkout")
    if _file_digest(root / "dataset/gemm_train.csv").hex() != _GEMM_DATA_SHA256:
        raise ValueError("PipeWeave GEMM dataset differs from the pinned LFS object")
    # Mirror the upstream loader's lexicographically latest timestamp selection.
    models = []
    for op in ("gemm", "attn", "rmsnorm", "siluandmul"):
        directory = root / model_directory / op
        versions = sorted(path for path in directory.iterdir() if path.is_dir())
        if not versions:
            raise FileNotFoundError(f"No PipeWeave checkpoint in {directory}")
        models.append(versions[-1] / f"{op}_mlp_model.pth")
    if _snapshot_digest(root, models) != _MODEL_SHA256[model_directory]:
        raise ValueError(f"PipeWeave checkpoints differ from the pinned {model_directory}")
