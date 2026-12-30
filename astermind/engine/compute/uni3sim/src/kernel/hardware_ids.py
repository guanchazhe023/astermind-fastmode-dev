"""Canonical hardware identifiers and the sole legacy-read alias map."""

from pathlib import Path
from typing import Dict


# Hardware descriptions own the set of configured targets. Registering a
# physical device does not also register operators or formulas.
_HARDWARE_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "hardware"
CANONICAL_HARDWARE_IDS = frozenset(path.stem for path in _HARDWARE_CONFIG_DIR.glob("*.yaml"))

# Shared SM90 source programs have explicit device bindings. Captures and
# device-specific programs declare their own, narrower support separately.
SM90_SOURCE_HARDWARE_IDS = ("nvidia_h200", "nvidia_h20")


# The three hardware the canonical evaluations cover, in report order.  This
# is the declaration every consumer used to restate as its own literal; the
# full registry above also holds the non-evaluated cards.
EVALUATED_HARDWARE_IDS = ("nvidia_a800", "metax_c500", "ascend_910b")


LEGACY_HARDWARE_ID_ALIASES: Dict[str, str] = {
    "a800": "nvidia_a800",
    "a800-sxm4-80gb": "nvidia_a800",
    "c500": "metax_c500",
    "c500-64gb": "metax_c500",
    "910b": "ascend_910b",
    "910b-64gb": "ascend_910b",
    "huawei_910b": "ascend_910b",
    "gemmini": "ucb_gemmini",
    "lpu": "groq_lpu",
    "hbm-pim-16gb": "samsung_hbm_pim",
    "pim": "samsung_hbm_pim",
    "dataflow": "ucb_gemmini",
}


def is_configured_hardware_id(name: str) -> bool:
    return (name in CANONICAL_HARDWARE_IDS or isinstance(name, str) and name.isidentifier()
            and (_HARDWARE_CONFIG_DIR / f"{name}.yaml").is_file())


def canonical_hardware_id(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError("hardware_id must be a non-empty string")
    normalized = value.strip().lower().replace(" ", "_")
    if normalized in LEGACY_HARDWARE_ID_ALIASES:
        return LEGACY_HARDWARE_ID_ALIASES[normalized]
    elif is_configured_hardware_id(normalized):
        return normalized
    else:
        raise ValueError(f"unknown hardware_id: {value!r}")
