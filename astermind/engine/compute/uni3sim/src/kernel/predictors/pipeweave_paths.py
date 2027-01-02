"""Locations for the external PipeWeave baseline and Midlayer's hardware configs."""

from pathlib import Path


_MIDLAYER_ROOT = Path(__file__).resolve().parents[3]
PIPEWEAVE_ROOT = (_MIDLAYER_ROOT.parent / "pipeweave").resolve()
PIPEWEAVE_CONFIG_DIR = _MIDLAYER_ROOT / "configs" / "baselines" / "pipeweave"
