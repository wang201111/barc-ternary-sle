# -*- coding: utf-8 -*-
"""Registry mapping a cleaning-method id to its implementation.

This is what makes ``--methods robust_tv`` work anywhere in the project, and
what lets an ablation record *which* cleaning method produced the data it
was trained and scored on. Every run should carry that id: a result is only
interpretable together with the cleaning that produced its data, and this
project has already been bitten once by results whose provenance had to be
reconstructed after the fact.

No cleaner registered here reads a binary saturation curve. An earlier
version did (``bcr_htv``, since replaced by ``robust_tv`` - see
:mod:`barc.screening.robust_tv` for why); this module no longer has a
``binary_dir`` parameter anywhere, and ``SYSTEM_SALTS`` below is display
metadata for axis labels, not a path to independent evidence used in
cleaning.
"""
from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

from .base import Cleaner, CleaningResult
from .baselines import (
    IQRCleaner,
    LOFCleaner,
    NoCleaner,
    RMTSPassthroughCleaner,
    ZScoreCleaner,
)
from .robust_tv import RobustTVCleaner
from .thresholds import ThresholdPolicy

logger = logging.getLogger(__name__)

#: Display order for tables and figures: control first, then the generic
#: detectors, then the incumbent, then the method producing the frozen
#: dataset.
DISPLAY_ORDER: Tuple[str, ...] = ("none", "zscore", "iqr", "lof", "rmts", "robust_tv")

#: Input-salt / output-salt names per system, for axis titles in figures
#: only. Not used by any cleaner.
SYSTEM_SALTS: Dict[str, Tuple[str, str]] = {
    "KCl_MgCl2_H2O": ("KCl", "MgCl2"),
    "KCl_NaCl_H2O": ("KCl", "NaCl"),
    "MgCl2_MgSO4_H2O": ("MgCl2", "MgSO4"),
}


def build_registry(*, policy: Optional[ThresholdPolicy] = None) -> Dict[str, Cleaner]:
    """Construct every cleaner.

    Args:
        policy: Deletion threshold for ``robust_tv``. ``None`` uses the
            package default; ``run_threshold_calibration.py`` passes a
            different coverage factor on each pass of its sweep.
    """
    return {
        "none": NoCleaner(),
        "zscore": ZScoreCleaner(),
        "iqr": IQRCleaner(),
        "lof": LOFCleaner(),
        "rmts": RMTSPassthroughCleaner(),
        "robust_tv": RobustTVCleaner(policy=policy),
    }


def get_cleaner(registry: Dict[str, Cleaner], method_id: str) -> Cleaner:
    """Look up a cleaner by id.

    Raises:
        KeyError: If the id is unknown, listing what is available.
    """
    if method_id not in registry:
        raise KeyError(
            f"Unknown cleaning method '{method_id}'. Available: {sorted(registry)}"
        )
    return registry[method_id]


def ordered_methods(registry: Dict[str, Cleaner]) -> Tuple[str, ...]:
    """Registered ids in :data:`DISPLAY_ORDER`, extras appended."""
    known = [m for m in DISPLAY_ORDER if m in registry]
    extra = sorted(set(registry) - set(DISPLAY_ORDER))
    return tuple(known + extra)


__all__ = [
    "Cleaner", "CleaningResult", "DISPLAY_ORDER", "RobustTVCleaner",
    "SYSTEM_SALTS", "ThresholdPolicy", "build_registry", "get_cleaner",
    "ordered_methods",
]
