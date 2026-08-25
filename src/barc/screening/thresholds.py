# -*- coding: utf-8 -*-
"""How far from the fitted surface a row has to sit before it is deleted.

This is the single most attackable number in the whole study, so it lives
in one module with its derivation attached rather than as a constant buried
in a fitting routine.

Why not a quantile of the residuals
-----------------------------------

The previous version scaled by the 85th percentile of ``|residual|`` and
called it a false-positive budget. That is indefensible for a reason that
has nothing to do with how well it was tuned: a quantile is defined against
the data's own ranking, so it flags the same share of rows no matter what -
15% of a flawless table and 15% of a catastrophic one. It cannot return
"this table is clean", and a reviewer asking *how do you know those 15% are
wrong rather than merely last* has no answer. The threshold must be an
absolute quantity in wt%, so that the number of deletions is an outcome of
the data rather than an input.

The form used
-------------

.. math:: \\tau = k \\sqrt{\\sigma_{\\mathrm{LOIO}}^2 + \\sigma_R^2}

Two independent error sources combined in quadrature - the standard
treatment of independent uncertainty components in GUM and ISO 5725 - then
multiplied by a coverage factor:

``sigma_LOIO``
    **How accurately the surface itself predicts.** Taken from the
    leave-one-isotherm-out validation that already runs to select
    ``lambda``: whole isotherms are held out, the surface is refitted
    without them, and the median absolute error on the held-out rows is
    converted to a standard-deviation equivalent by the usual
    :data:`MAD_TO_SIGMA` factor. Held-out by construction, so no row helps
    set the scale it is later judged against.

    This is the component the old MAD-based scale got wrong. A MAD of the
    *in-sample* residuals is a centre-of-distribution statistic dominated
    by the many rows the surface happens to pass close to (median
    ``|residual|`` about 0.4 wt% in KCl-MgCl2-H2O), so it charged the
    surface's own approximation error to the data and down-weighted 87 of
    390 ordinary rows.

``sigma_R``
    **How far independent literature sources normally disagree.**
    Estimated from rows reporting the same condition, restricted to pairs
    from *different* ``verified_source_reference`` values, because the same
    compilation transcribed twice says nothing about reproducibility - and
    there are enough such duplicates here to collapse a median-based
    estimate to exactly zero. See :func:`estimate_reproducibility_sigma`
    for why the estimator is quantile-based rather than a plain pooled
    standard deviation.

``k``
    **The coverage factor - the one free number.** Defaults to
    :data:`DEFAULT_COVERAGE_FACTOR` = 3.0, the classical three-sigma
    convention; 2.8 is the ISO 5725-6 critical difference for two
    independent results and 2.0 is the GUM 95% expanded-uncertainty factor,
    so several defensible values exist and the choice should be made from
    evidence. ``run_threshold_calibration.py`` sweeps ``k`` and reports what
    each value does to the exclusion count, to the known-error control rows,
    and to the residual contradictions left in the table, so the value can
    be argued from a printed operating characteristic instead of asserted.

Both sigmas are measured per system, from that system's own data, and are
written into the run manifest - so the threshold behind any dataset can be
recomputed from the report alone, without rerunning anything.

Only ``temperature_C``, ``solute_1_wt_pct`` and ``solute_2_wt_pct`` are
read here, plus ``verified_source_reference`` to tell literature sources
apart. No solid-phase or other label enters any of it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Median-absolute to standard-deviation conversion for a normal
#: distribution (``1 / 0.6745``). Applied to the LOIO median error.
MAD_TO_SIGMA = 1.4826

#: Coverage factor. 3.0 is the three-sigma convention. The calibration
#: script exists so this can be chosen from measured behaviour instead of
#: taken on faith.
DEFAULT_COVERAGE_FACTOR = 3.0

#: Values with a stated pedigree, reported next to whichever one is used.
COVERAGE_FACTOR_NOTES: Dict[float, str] = {
    2.0: "GUM expanded uncertainty, k=2 (about 95% coverage)",
    2.8: "ISO 5725-6 critical difference between two independent results (1.96*sqrt(2))",
    3.0: "classical three-sigma rule (about 99.7% coverage)",
    3.5: "conservative; close to the Chauvenet cut for n in the high hundreds",
    4.0: "very conservative - only grossly discrepant rows are removed",
}

#: Lower bound on the threshold in wt%. If a system's rows happen to be
#: near-duplicates, both sigmas can be driven toward zero, after which every
#: ordinary measurement looks discrepant. This floor is the resolution these
#: tables are actually printed at. It is a floor, never the operating value:
#: whenever it binds, the manifest says so explicitly.
MIN_THRESHOLD_WT_PCT = 0.5

THRESHOLD_MODES: Tuple[str, ...] = (
    "sigma_combined",   # k * sqrt(sigma_LOIO^2 + sigma_R^2)     [default]
    "sigma_loio",       # k * sigma_LOIO alone
    "sigma_repro",      # k * sigma_R alone (ISO 5725-6 with k=2.8)
    "absolute_wt_pct",  # a flat wt% constant
)

#: Tolerances for deciding two rows describe the same measurement
#: condition. Set to how these tables are printed - temperatures to 0.5 C,
#: compositions to two decimals - rather than tuned.
CONDITION_T_TOL_C = 0.5
CONDITION_X_TOL_WT_PCT = 0.25

#: Quantile of the pairwise disagreements used as the robust scale, and the
#: matching normal quantile. See :func:`estimate_reproducibility_sigma`.
REPRO_QUANTILE = 0.90


# ==============================================================================
# Reproducibility of the literature itself
# ==============================================================================

@dataclass(frozen=True)
class ReproducibilityEstimate:
    """What independent sources measuring the same condition disagree by.

    Attributes:
        sigma_wt_pct: The estimate.
        n_pairs: Cross-source pairs it was computed from.
        n_conditions: Distinct conditions contributing at least one pair.
        n_sources: Distinct source references involved.
        estimator: Which estimator ran, for the manifest.
        note: Why a fallback was taken, when one was.
    """

    sigma_wt_pct: float
    n_pairs: int
    n_conditions: int
    n_sources: int
    estimator: str
    note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "sigma_repro_wt_pct": self.sigma_wt_pct,
            "repro_n_pairs": self.n_pairs,
            "repro_n_conditions": self.n_conditions,
            "repro_n_sources": self.n_sources,
            "repro_estimator": self.estimator,
            "repro_note": self.note,
        }


def estimate_reproducibility_sigma(
    frame: pd.DataFrame,
    *,
    source_column: str = "verified_source_reference",
    quantile: float = REPRO_QUANTILE,
    min_pairs: int = 20,
    fallback_wt_pct: float = MIN_THRESHOLD_WT_PCT,
) -> ReproducibilityEstimate:
    """Reproducibility standard deviation between independent sources.

    Rows are grouped by matched condition - temperature to
    :data:`CONDITION_T_TOL_C`, input composition to
    :data:`CONDITION_X_TOL_WT_PCT` - and every pair of rows inside a group
    that comes from **two different source references** contributes one
    absolute disagreement ``|y_i - y_j|``. Same-source pairs are dropped:
    one compilation quoting another is not two measurements, and including
    those pairs is what collapsed the earlier MAD-based estimate to zero.

    Two independent results with standard deviation ``sigma_R`` have a
    difference distributed as a half-normal with scale ``sigma_R*sqrt(2)``,
    so a quantile of the observed differences maps back to ``sigma_R`` by

    .. math:: \\sigma_R = q_p / (\\sqrt{2}\\, z_{(1+p)/2})

    which is the ISO 5725-6 critical-difference relation read backwards.

    **Why a quantile rather than a pooled standard deviation.** The
    textbook pooled estimator is not robust, and these tables contain a
    small number of "same condition" pairs that are not replicates at all -
    two different equilibria recorded at the same ``(T, x)``, differing by
    20 wt%. On the real KCl-MgCl2-H2O pool the pooled estimator returns
    4.54 wt%, which would set a threshold of 13.6 wt% at ``k=3`` and clean
    nothing. The 90th percentile is unaffected by that handful of pairs and
    returns 1.12 wt%. A MAD would be robust too but returns exactly 0.00 on
    two of the three systems, because most same-condition pairs are
    identical values quoted by two compilations. The quantile is the
    estimator that survives both failure modes, and it is reported with its
    pair count so the reader can see how much evidence is behind it.

    Args:
        frame: Rows to estimate from - normally the whole pool.
        source_column: Column identifying the literature source.
        quantile: Which quantile of the pairwise disagreements to use.
        min_pairs: Below this many cross-source pairs the estimate is not
            trusted and ``fallback_wt_pct`` is returned.
        fallback_wt_pct: Value used when replication is too thin.

    Returns:
        A :class:`ReproducibilityEstimate`; check ``estimator`` to see
        whether the fallback was taken.
    """
    from scipy.stats import norm  # noqa: WPS433 - heavy import, local by design

    y = pd.to_numeric(frame["solute_2_wt_pct"], errors="coerce").to_numpy(dtype=np.float64)
    T = pd.to_numeric(frame["temperature_C"], errors="coerce").to_numpy(dtype=np.float64)
    x = pd.to_numeric(frame["solute_1_wt_pct"], errors="coerce").to_numpy(dtype=np.float64)
    sources = (
        frame[source_column].astype(str).to_numpy()
        if source_column in frame.columns
        else np.array(["__unknown__"] * len(frame))
    )
    work = pd.DataFrame({
        "y": y,
        "src": sources,
        "kT": np.round(T / CONDITION_T_TOL_C),
        "kx": np.round(x / CONDITION_X_TOL_WT_PCT),
    })
    work = work[np.isfinite(work["y"]) & np.isfinite(work["kT"]) & np.isfinite(work["kx"])]

    gaps: list = []
    n_conditions = 0
    used_sources: set = set()
    for _, group in work.groupby(["kT", "kx"]):
        if len(group) < 2 or group["src"].nunique() < 2:
            continue
        values = group["y"].to_numpy(dtype=np.float64)
        labels = group["src"].to_numpy()
        upper = np.triu_indices(len(values), 1)
        cross = labels[upper[0]] != labels[upper[1]]
        if not cross.any():
            continue
        gaps.extend(np.abs(values[upper[0]] - values[upper[1]])[cross].tolist())
        n_conditions += 1
        used_sources.update(labels.tolist())

    if len(gaps) < min_pairs:
        return ReproducibilityEstimate(
            sigma_wt_pct=float(fallback_wt_pct), n_pairs=len(gaps),
            n_conditions=n_conditions, n_sources=len(used_sources),
            estimator="fallback",
            note=(f"only {len(gaps)} cross-source pairs (need {min_pairs}); "
                  f"fell back to {fallback_wt_pct} wt%"),
        )
    z = float(norm.ppf((1.0 + float(quantile)) / 2.0))
    sigma = float(np.quantile(np.asarray(gaps, dtype=np.float64), quantile)
                  / (np.sqrt(2.0) * z))
    return ReproducibilityEstimate(
        sigma_wt_pct=sigma, n_pairs=len(gaps), n_conditions=n_conditions,
        n_sources=len(used_sources),
        estimator=f"cross_source_pairwise_q{quantile:g}_halfnormal",
    )


# ==============================================================================
# Policy
# ==============================================================================

@dataclass(frozen=True)
class ResolvedThreshold:
    """One threshold in wt%, carrying everything needed to justify it.

    Attributes:
        value_wt_pct: The number actually applied.
        mode: Which :data:`THRESHOLD_MODES` entry produced it.
        coverage_factor: ``k``.
        sigma_loio_wt_pct: Held-out surface error component.
        sigma_repro_wt_pct: Literature reproducibility component.
        floor_applied: Whether :data:`MIN_THRESHOLD_WT_PCT` was binding.
            Reported because a binding floor means the measured scale was
            degenerate, which the reader should know about.
    """

    value_wt_pct: float
    mode: str
    coverage_factor: float
    sigma_loio_wt_pct: float
    sigma_repro_wt_pct: float
    floor_applied: bool

    def as_dict(self) -> Dict[str, Any]:
        return {
            "threshold_wt_pct": self.value_wt_pct,
            "threshold_mode": self.mode,
            "coverage_factor": self.coverage_factor,
            "sigma_loio_wt_pct": self.sigma_loio_wt_pct,
            "sigma_repro_wt_pct": self.sigma_repro_wt_pct,
            "threshold_floor_applied": self.floor_applied,
        }


@dataclass(frozen=True)
class ThresholdPolicy:
    """Fixed rule turning the two measured scales into a deletion threshold.

    Immutable, and carried into the manifest verbatim, so "what threshold
    produced this dataset" has one answer that does not require reading the
    code.

    Attributes:
        mode: One of :data:`THRESHOLD_MODES`.
        coverage_factor: ``k``.
        absolute_wt_pct: Used only by ``absolute_wt_pct`` mode, which exists
            so the sensitivity of the conclusions to the *form* of the
            threshold can be reported, not just to its value.
        floor_wt_pct: Lower bound; see :data:`MIN_THRESHOLD_WT_PCT`.
    """

    mode: str = "sigma_combined"
    coverage_factor: float = DEFAULT_COVERAGE_FACTOR
    absolute_wt_pct: float = 2.0
    floor_wt_pct: float = MIN_THRESHOLD_WT_PCT

    def __post_init__(self) -> None:
        if self.mode not in THRESHOLD_MODES:
            raise ValueError(
                f"Unknown threshold mode '{self.mode}'. Available: {list(THRESHOLD_MODES)}"
            )
        if self.coverage_factor <= 0:
            raise ValueError(f"coverage_factor must be positive, got {self.coverage_factor}")

    def resolve(
        self,
        *,
        sigma_loio_wt_pct: float,
        sigma_repro_wt_pct: float,
    ) -> ResolvedThreshold:
        """Compute the threshold in wt%.

        Args:
            sigma_loio_wt_pct: Held-out surface prediction error.
            sigma_repro_wt_pct: Literature reproducibility.

        Returns:
            A :class:`ResolvedThreshold`.
        """
        loio = float(sigma_loio_wt_pct) if np.isfinite(sigma_loio_wt_pct) else 0.0
        repro = float(sigma_repro_wt_pct) if np.isfinite(sigma_repro_wt_pct) else 0.0
        k = float(self.coverage_factor)

        if self.mode == "sigma_combined":
            raw = k * float(np.hypot(loio, repro))
        elif self.mode == "sigma_loio":
            raw = k * loio
        elif self.mode == "sigma_repro":
            raw = k * repro
        else:  # absolute_wt_pct
            raw = float(self.absolute_wt_pct)

        value = max(raw, float(self.floor_wt_pct))
        return ResolvedThreshold(
            value_wt_pct=value, mode=self.mode, coverage_factor=k,
            sigma_loio_wt_pct=loio, sigma_repro_wt_pct=repro,
            floor_applied=bool(value > raw + 1e-12),
        )

    def describe(self) -> Dict[str, Any]:
        """Flat description for the run manifest."""
        return {
            "mode": self.mode,
            "coverage_factor": self.coverage_factor,
            "coverage_factor_note": COVERAGE_FACTOR_NOTES.get(
                float(self.coverage_factor), "chosen from the calibration sweep"
            ),
            "absolute_wt_pct": self.absolute_wt_pct,
            "floor_wt_pct": self.floor_wt_pct,
            "formula": {
                "sigma_combined": "k * sqrt(sigma_LOIO^2 + sigma_repro^2)",
                "sigma_loio": "k * sigma_LOIO",
                "sigma_repro": "k * sigma_repro",
                "absolute_wt_pct": "a fixed wt% constant",
            }[self.mode],
        }


# ==============================================================================
# Label-free objective for the calibration sweep
# ==============================================================================

def count_condition_conflicts(
    frame: pd.DataFrame,
    tolerance_wt_pct: float,
) -> Dict[str, Any]:
    """Row pairs a single-valued surface cannot both satisfy.

    Two rows at the same ``(T, x)`` whose reported values differ by more
    than ``tolerance_wt_pct`` are mutually inconsistent for any model of the
    form ``y = f(T, x)``: whatever it predicts there, one of them is wrong
    by more than the literature's own reproducibility. Counting them gives
    the cleaning step an objective that needs **no labels at all** - not
    solid phase, not a hand-curated list of bad rows - and it is precisely
    the quantity the cleaning exists to reduce, which is what makes it the
    right thing for the calibration sweep to plot against ``k``.

    Deliberately a diagnostic and never an exclusion rule: knowing that two
    rows contradict each other does not say which of them to delete.

    Args:
        frame: Rows to check, normally after exclusions are applied.
        tolerance_wt_pct: Disagreement below this is ordinary scatter.

    Returns:
        Conflicting pair count, rows involved, and the worst disagreement.
    """
    T = pd.to_numeric(frame["temperature_C"], errors="coerce").to_numpy(dtype=np.float64)
    x = pd.to_numeric(frame["solute_1_wt_pct"], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(frame["solute_2_wt_pct"], errors="coerce").to_numpy(dtype=np.float64)
    keys = pd.DataFrame({
        "kT": np.round(T / CONDITION_T_TOL_C),
        "kx": np.round(x / CONDITION_X_TOL_WT_PCT),
        "y": y,
        "pos": np.arange(len(frame)),
    })
    keys = keys[np.isfinite(keys["kT"]) & np.isfinite(keys["kx"]) & np.isfinite(keys["y"])]

    n_pairs, worst = 0, 0.0
    involved: set = set()
    for _, group in keys.groupby(["kT", "kx"]):
        if len(group) < 2:
            continue
        values = group["y"].to_numpy(dtype=np.float64)
        positions = group["pos"].to_numpy()
        upper = np.triu_indices(len(values), 1)
        gaps = np.abs(values[upper[0]] - values[upper[1]])
        flagged = gaps > tolerance_wt_pct
        if not flagged.any():
            continue
        n_pairs += int(flagged.sum())
        worst = max(worst, float(gaps[flagged].max()))
        involved.update(positions[upper[0][flagged]].tolist())
        involved.update(positions[upper[1][flagged]].tolist())
    return {
        "tolerance_wt_pct": float(tolerance_wt_pct),
        "n_conflicting_pairs": int(n_pairs),
        "n_rows_involved": int(len(involved)),
        "worst_disagreement_wt_pct": float(worst),
    }


__all__ = [
    "CONDITION_T_TOL_C",
    "CONDITION_X_TOL_WT_PCT",
    "COVERAGE_FACTOR_NOTES",
    "DEFAULT_COVERAGE_FACTOR",
    "MAD_TO_SIGMA",
    "MIN_THRESHOLD_WT_PCT",
    "REPRO_QUANTILE",
    "THRESHOLD_MODES",
    "ReproducibilityEstimate",
    "ResolvedThreshold",
    "ThresholdPolicy",
    "count_condition_conflicts",
    "estimate_reproducibility_sigma",
]
