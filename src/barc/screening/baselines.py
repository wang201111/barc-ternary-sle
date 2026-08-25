# -*- coding: utf-8 -*-
"""Baseline cleaning methods, for comparison against robust_tv.

These exist to be *compared against*, not because they are expected to win.
Three of them (z-score, IQR, LOF) are the generic outlier detectors that a
reviewer will ask about, and the honest reason to include them is that
showing a domain-aware method beats generic detectors is a much stronger
claim than asserting it. All three share one blind spot worth stating: they
score a point against the *global* spread of the data, so on a solubility
surface - where the output legitimately varies from ~0 to ~50 wt% across
composition - they confuse "far from the middle of the data" with "wrong".
That is not a strawman setup; it is the actual, documented failure mode, and
the comparison should show it.

Also here:

* ``none`` - no cleaning, uniform weights. The control. Without it there is
  no way to tell whether cleaning helped at all.
* ``rmts`` - pass through the reliability weights the project's existing
  stage-1 RMTS cleaning already computed, so the incumbent method appears in
  the same table under the same interface as the challengers.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .base import CleaningResult, attach_status, hard_invalid_mask, validate_frame

logger = logging.getLogger(__name__)

Z_THRESHOLD = 3.0
IQR_MULTIPLIER = 1.5
#: Reliability below this counts as excluded when RMTS is used as a
#: selectable cleaner. RMTS itself never defined a cut - it was designed to
#: emit a weight - so this is a comparison convenience, not an RMTS value.
RMTS_RELIABILITY_CUT = 0.5
LOF_N_NEIGHBOURS = 20
#: LOF above this counts as an outlier. 1.0 means "as dense as its
#: neighbours"; 1.5 is the value this baseline has always used, kept so the
#: switch from weights to verdicts changes no baseline's behaviour.
LOF_THRESHOLD = 1.5


def _beyond(score: np.ndarray, threshold: float) -> np.ndarray:
    """Rows whose anomaly score exceeds the method's own cut.

    These detectors were natively binary and an earlier version softened
    them into continuous weights so they would sit on the same scale as the
    project's model-based cleaner. That cleaner is binary now too, so the
    softening is gone and each baseline is back to the decision it actually
    makes: the comparison is between what the methods *detect*, and
    inventing a decay curve around each one's cut only obscured that.
    """
    score = np.abs(np.asarray(score, dtype=np.float64))
    return np.nan_to_num(score, nan=0.0) > float(threshold)


# ==============================================================================
# No cleaning - the control
# ==============================================================================

class NoCleaner:
    """Uniform weights. Only hard-invalid rows are zeroed."""

    method_id = "none"
    display_name = "No cleaning (control)"
    is_model_based = False

    def clean(self, frame: pd.DataFrame, *, system_id: str,
              reference: Optional[pd.DataFrame] = None) -> CleaningResult:
        validate_frame(frame, who=f"{self.method_id}/{system_id}")
        out = frame.copy()
        invalid = hard_invalid_mask(out)
        out["cleaning_invalid"] = invalid
        attach_status(
            out, excluded=invalid, rule="invalid",
            reason="non-finite, negative, or a composition summing past 100 wt%",
        )
        return CleaningResult(frame=out, method=self.method_id, params={},
                              diagnostics={"n_hard_invalid": int(invalid.sum()),
                                           "n_excluded": int(invalid.sum())})


# ==============================================================================
# Generic statistical detectors
# ==============================================================================

class ZScoreCleaner:
    """Robust z-score of the output mass fraction, per temperature bin.

    Binning by temperature is a deliberate concession in the baseline's
    favour: a plain global z-score on a solubility surface would be almost
    meaningless, and beating a strawman proves nothing. Even binned, the
    score still measures distance from the bin's centre rather than distance
    from the local trend, so a legitimately steep isotherm still reads as
    anomalous at both ends.
    """

    method_id = "zscore"
    display_name = "Robust z-score (temperature-binned)"
    is_model_based = False

    def __init__(self, bin_width_C: float = 5.0, threshold: float = Z_THRESHOLD) -> None:
        self.bin_width_C = float(bin_width_C)
        self.threshold = float(threshold)

    def clean(self, frame: pd.DataFrame, *, system_id: str,
              reference: Optional[pd.DataFrame] = None) -> CleaningResult:
        validate_frame(frame, who=f"{self.method_id}/{system_id}")
        out = frame.copy()
        invalid = hard_invalid_mask(out)
        T = pd.to_numeric(out["temperature_C"], errors="coerce").to_numpy(dtype=np.float64)
        y = pd.to_numeric(out["solute_2_wt_pct"], errors="coerce").to_numpy(dtype=np.float64)
        bins = np.floor(np.nan_to_num(T) / self.bin_width_C) * self.bin_width_C

        score = np.zeros(len(out))
        for b in np.unique(bins):
            mask = (bins == b) & ~invalid
            if mask.sum() < 4:
                continue
            values = y[mask]
            median = np.median(values)
            mad = max(1.4826 * np.median(np.abs(values - median)), 1e-6)
            score[mask] = (values - median) / mad

        flagged = _beyond(score, self.threshold)
        out["zscore"] = np.where(invalid, np.nan, score)
        out["cleaning_invalid"] = invalid
        attach_status(
            out, excluded=invalid | flagged,
            rule=np.where(invalid, "invalid", "zscore_outlier").astype(object),
            reason=np.where(
                invalid, "non-finite, negative, or a composition summing past 100 wt%",
                f"robust z-score past {self.threshold:g} within its "
                f"{self.bin_width_C:g} C temperature bin",
            ).astype(object),
        )
        return CleaningResult(
            frame=out, method=self.method_id,
            params={"bin_width_C": self.bin_width_C, "threshold": self.threshold},
            diagnostics={"n_beyond_threshold": int(flagged.sum()),
                         "n_excluded": int((invalid | flagged).sum())},
        )


class IQRCleaner:
    """Tukey interquartile-range fence on the output, per temperature bin.

    Same binning concession as the z-score baseline, and the same structural
    limitation: a fence around the bin's quartiles knows nothing about where
    in composition a point sits.
    """

    method_id = "iqr"
    display_name = "Tukey IQR fence (temperature-binned)"
    is_model_based = False

    def __init__(self, bin_width_C: float = 5.0, multiplier: float = IQR_MULTIPLIER) -> None:
        self.bin_width_C = float(bin_width_C)
        self.multiplier = float(multiplier)

    def clean(self, frame: pd.DataFrame, *, system_id: str,
              reference: Optional[pd.DataFrame] = None) -> CleaningResult:
        validate_frame(frame, who=f"{self.method_id}/{system_id}")
        out = frame.copy()
        invalid = hard_invalid_mask(out)
        T = pd.to_numeric(out["temperature_C"], errors="coerce").to_numpy(dtype=np.float64)
        y = pd.to_numeric(out["solute_2_wt_pct"], errors="coerce").to_numpy(dtype=np.float64)
        bins = np.floor(np.nan_to_num(T) / self.bin_width_C) * self.bin_width_C

        # Excess beyond the fence, in fence-widths. Reported as evidence;
        # the verdict itself is simply whether the row is outside the fence.
        excess = np.zeros(len(out))
        for b in np.unique(bins):
            mask = (bins == b) & ~invalid
            if mask.sum() < 4:
                continue
            values = y[mask]
            q1, q3 = np.percentile(values, [25, 75])
            iqr = max(q3 - q1, 1e-6)
            low, high = q1 - self.multiplier * iqr, q3 + self.multiplier * iqr
            excess[mask] = np.maximum(np.maximum(low - values, values - high), 0.0) / iqr

        flagged = excess > 0.0
        out["iqr_excess"] = np.where(invalid, np.nan, excess)
        out["cleaning_invalid"] = invalid
        attach_status(
            out, excluded=invalid | flagged,
            rule=np.where(invalid, "invalid", "iqr_outlier").astype(object),
            reason=np.where(
                invalid, "non-finite, negative, or a composition summing past 100 wt%",
                f"outside the Tukey {self.multiplier:g}x IQR fence of its "
                f"{self.bin_width_C:g} C temperature bin",
            ).astype(object),
        )
        return CleaningResult(
            frame=out, method=self.method_id,
            params={"bin_width_C": self.bin_width_C, "multiplier": self.multiplier},
            diagnostics={"n_outside_fence": int(flagged.sum()),
                         "n_excluded": int((invalid | flagged).sum())},
        )


class LOFCleaner:
    """Local Outlier Factor on standardised ``(T, x, y)``.

    Standardising all three axes first is required, not cosmetic: LOF is a
    distance method, and temperature spans hundreds of units while mass
    fractions span tens, so on raw axes it would be a temperature detector.

    LOF is genuinely local, which makes it the strongest of the three generic
    baselines here. Its remaining weakness on this data is that "local" is
    measured in the full 3-D cloud, so points from different solid-phase
    branches that happen to be close in ``(T, x, y)`` are treated as
    neighbours even though they lie on different equilibrium curves.
    """

    method_id = "lof"
    display_name = "Local Outlier Factor"
    is_model_based = False

    def __init__(self, n_neighbours: int = LOF_N_NEIGHBOURS) -> None:
        self.n_neighbours = int(n_neighbours)

    def clean(self, frame: pd.DataFrame, *, system_id: str,
              reference: Optional[pd.DataFrame] = None) -> CleaningResult:
        from sklearn.neighbors import LocalOutlierFactor  # noqa: WPS433
        from sklearn.preprocessing import StandardScaler  # noqa: WPS433

        validate_frame(frame, who=f"{self.method_id}/{system_id}")
        out = frame.copy()
        invalid = hard_invalid_mask(out)
        usable = ~invalid
        score = np.ones(len(out))

        if usable.sum() > self.n_neighbours + 1:
            features = StandardScaler().fit_transform(
                out.loc[usable, ["temperature_C", "solute_1_wt_pct", "solute_2_wt_pct"]]
                .apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            )
            estimator = LocalOutlierFactor(
                n_neighbors=min(self.n_neighbours, len(features) - 1)
            )
            estimator.fit_predict(features)
            score[usable] = -estimator.negative_outlier_factor_
        else:
            logger.warning(
                "%s/%s: only %d usable rows for LOF with n_neighbours=%d; "
                "keeping every row rather than scoring on too few points",
                self.method_id, system_id, int(usable.sum()), self.n_neighbours,
            )

        # LOF ~1 means "as dense as its neighbours"; >1 means more isolated.
        flagged = _beyond(score, LOF_THRESHOLD)
        out["lof_score"] = np.where(invalid, np.nan, score)
        out["cleaning_invalid"] = invalid
        attach_status(
            out, excluded=invalid | flagged,
            rule=np.where(invalid, "invalid", "lof_outlier").astype(object),
            reason=np.where(
                invalid, "non-finite, negative, or a composition summing past 100 wt%",
                f"local outlier factor above {LOF_THRESHOLD:g}: markedly more "
                "isolated than its neighbours in standardised (T, x, y)",
            ).astype(object),
        )
        return CleaningResult(
            frame=out, method=self.method_id,
            params={"n_neighbours": self.n_neighbours, "threshold": LOF_THRESHOLD},
            diagnostics={f"n_score_above_{LOF_THRESHOLD:g}": int(flagged.sum()),
                         "n_excluded": int((invalid | flagged).sum())},
        )


# ==============================================================================
# The incumbent
# ==============================================================================

class RMTSPassthroughCleaner:
    """Reuse the reliability weights stage-1 RMTS already computed.

    No refitting happens here: this reads ``rmts_reliability`` from the
    stage-1 tables so the incumbent method sits in the comparison under the
    same interface as everything else. Rows without a stored reliability -
    which includes every test-set row, because stage-1 RMTS was only ever run
    on the training pool - are kept and counted in
    ``n_missing_reliability``. That number is itself the finding: it is
    exactly how much of the data the incumbent method never scored.

    Turning RMTS's continuous reliability into a verdict needs a cut, and
    :data:`RMTS_RELIABILITY_CUT` is it. There is no canonical value, which
    is the honest reason this method sits in the comparison as an incumbent
    baseline rather than as the method that produces the frozen dataset.
    """

    method_id = "rmts"
    display_name = "RMTS reliability (stage-1, incumbent)"
    is_model_based = True

    def clean(self, frame: pd.DataFrame, *, system_id: str,
              reference: Optional[pd.DataFrame] = None) -> CleaningResult:
        validate_frame(frame, who=f"{self.method_id}/{system_id}")
        out = frame.copy()
        invalid = hard_invalid_mask(out)

        if "rmts_reliability" in out.columns:
            reliability = pd.to_numeric(out["rmts_reliability"], errors="coerce").to_numpy()
        else:
            reliability = np.full(len(out), np.nan)
        missing = ~np.isfinite(reliability)
        flagged = ~missing & (np.nan_to_num(reliability, nan=1.0) < RMTS_RELIABILITY_CUT)

        out["cleaning_invalid"] = invalid
        out["rmts_reliability_missing"] = missing
        attach_status(
            out, excluded=invalid | flagged,
            rule=np.where(invalid, "invalid", "rmts_low_reliability").astype(object),
            reason=np.where(
                invalid, "non-finite, negative, or a composition summing past 100 wt%",
                f"stage-1 RMTS reliability below {RMTS_RELIABILITY_CUT:g}",
            ).astype(object),
        )
        if missing.any():
            logger.info(
                "%s/%s: %d of %d rows have no stored RMTS reliability "
                "(stage-1 RMTS scored the training pool only); given weight 1.0",
                self.method_id, system_id, int(missing.sum()), len(out),
            )
        return CleaningResult(
            frame=out, method=self.method_id, params={},
            diagnostics={"n_missing_reliability": int(missing.sum()),
                         "n_excluded": int((invalid | flagged).sum()),
                         "reliability_cut": RMTS_RELIABILITY_CUT},
        )
