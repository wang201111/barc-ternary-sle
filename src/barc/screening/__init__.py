# -*- coding: utf-8 -*-
"""Selectable cleaning methods for the solubility tables.

Every method returns a binary ``cleaning_status`` per row - see
:mod:`barc.screening.base` - and the threshold behind ``robust_tv``'s
verdict is defined in :mod:`barc.screening.thresholds`. No cleaner here
reads a binary saturation curve; see :mod:`barc.screening.robust_tv` for
why an earlier version that anchored to one was removed.
"""
from __future__ import annotations

from .base import (
    STATUS_EXCLUDED,
    STATUS_KEPT,
    Cleaner,
    CleaningResult,
    attach_status,
    excluded_mask,
    hard_invalid_mask,
    validate_frame,
)
from .baselines import (
    IQRCleaner,
    LOFCleaner,
    NoCleaner,
    RMTSPassthroughCleaner,
    ZScoreCleaner,
)
from .robust_tv import RobustTVCleaner
from .thresholds import (
    COVERAGE_FACTOR_NOTES,
    DEFAULT_COVERAGE_FACTOR,
    THRESHOLD_MODES,
    ThresholdPolicy,
    count_condition_conflicts,
    estimate_reproducibility_sigma,
)
from .registry import (
    DISPLAY_ORDER,
    SYSTEM_SALTS,
    build_registry,
    get_cleaner,
    ordered_methods,
)

__all__ = [
    "COVERAGE_FACTOR_NOTES", "Cleaner", "CleaningResult",
    "DEFAULT_COVERAGE_FACTOR", "DISPLAY_ORDER", "IQRCleaner", "LOFCleaner",
    "NoCleaner", "RMTSPassthroughCleaner", "RobustTVCleaner",
    "STATUS_EXCLUDED", "STATUS_KEPT", "SYSTEM_SALTS", "THRESHOLD_MODES",
    "ThresholdPolicy", "ZScoreCleaner", "attach_status", "build_registry",
    "count_condition_conflicts", "estimate_reproducibility_sigma",
    "excluded_mask", "get_cleaner", "hard_invalid_mask", "ordered_methods",
    "validate_frame",
]
