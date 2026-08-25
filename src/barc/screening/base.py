# -*- coding: utf-8 -*-
"""Common interface every cleaning method in this package implements.

Cleaning is a single, frozen preprocessing step, run once over the whole
pool before any split - not a selectable axis of the ablation. Every arm
downstream (A0 through A7, D0, D1) trains on and is scored against exactly
the same surviving rows; see :mod:`barc.screening.robust_tv` for why
this matters more than it might first appear (a cleaner that shared an
assumption with one of the ablated modules would not be neutral about the
question the ablation is asking, even though every arm would still see
identical data).

The methods here other than ``robust_tv`` - ``none``, ``zscore``, ``iqr``,
``lof``, ``rmts`` - exist as comparators for the paper: if the same rows
would be excluded whichever of them produced the frozen dataset, that is a
reportable robustness result. They are not alternative inputs an experiment
would ever be pointed at.

Binary, not a weight
--------------------

Every method returns a **verdict**, ``cleaning_status`` in
{``kept``, ``excluded``}, and not a continuous weight. Three reasons:

1. The reported metric was always binary. ``test_full_r2`` is an ordinary
   unweighted R^2 over the rows that survive - a row is in it or it is not.
   Keeping training weights continuous while the evaluation side was binary
   meant two standards for one judgement.
2. The judgements themselves are binary. A row either was transcribed
   correctly or was not. ``0.63`` does not describe a physical state and
   cannot be defended in review: *what is two-thirds of a row* has no
   answer.
3. A continuous weight hides where the decision was made. With a status and
   a reason, every deletion can be listed, counted and argued with.

The continuous evidence is still computed and still written out
(``rtv_residual_wt_pct``, ``rtv_threshold_wt_pct``, each method's own
diagnostic columns). It is evidence for an auditable decision now, not a
coefficient multiplied into a loss.

Conventions every implementation follows:

* **A cleaner never deletes a row.** It sets ``cleaning_status`` and
  ``cleaning_reason`` and passes the row on with its verdict attached. Rows
  are dropped exactly once, later, when the frozen training and test tables
  are written - and the fully annotated table is kept beside them so any
  deletion can be looked up.
* **Hard-invalid rows** (non-finite, out of physical range) are excluded by
  every method, so that decision is not a difference between methods.
* ``sample_weight`` survives as ``1.0`` for kept and ``0.0`` for excluded,
  purely so existing downstream code keeps running unchanged. It is an
  indicator, not a weight, and nothing should tune it.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("temperature_C", "solute_1_wt_pct", "solute_2_wt_pct")

#: The verdict column. Exactly two values, and nothing downstream should
#: ever invent a third.
STATUS_COLUMN = "cleaning_status"
STATUS_KEPT = "kept"
STATUS_EXCLUDED = "excluded"

#: Machine-readable id of the rule that produced the verdict (``""`` when
#: the row was kept), so exclusions can be counted by cause.
RULE_COLUMN = "cleaning_rule"

#: Human-readable justification, written for whoever audits a deletion
#: months from now without this code in front of them.
REASON_COLUMN = "cleaning_reason"


# ==============================================================================
# Result container
# ==============================================================================

@dataclass
class CleaningResult:
    """What every cleaner returns.

    Attributes:
        frame: The input rows, unchanged, plus ``sample_weight`` and any
            method-specific diagnostic columns. Same length and order as the
            input - no row is ever dropped.
        method: Registry id of the method that produced this.
        params: Selected hyper-parameters (e.g. the chosen ``lambda``), for
            the run manifest.
        diagnostics: Method-level numbers worth reporting - training
            residual, LOIO error, fraction down-weighted, and so on.
    """

    frame: pd.DataFrame
    method: str
    params: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        """One flat row per (system, method) for the comparison table."""
        excluded = excluded_mask(self.frame)
        n_rows = int(len(self.frame))
        by_rule = (
            self.frame.loc[excluded, RULE_COLUMN].value_counts().to_dict()
            if RULE_COLUMN in self.frame.columns and bool(excluded.any()) else {}
        )
        return {
            "method": self.method,
            "n_rows": n_rows,
            "n_kept": n_rows - int(excluded.sum()),
            "n_excluded": int(excluded.sum()),
            "excluded_fraction": float(excluded.mean()) if n_rows else float("nan"),
            **{f"n_excluded_{rule}": int(count) for rule, count in sorted(by_rule.items())},
            **{f"param_{k}": v for k, v in self.params.items()},
            **self.diagnostics,
        }


# ==============================================================================
# Protocol
# ==============================================================================

class Cleaner(Protocol):
    """Structural type every cleaning method satisfies."""

    method_id: str
    display_name: str
    #: Whether this method fits a model of the solubility surface. Methods
    #: that do share assumptions with some of the ablated modules, which is
    #: exactly why the comparison across methods is worth reporting.
    is_model_based: bool

    def clean(
        self,
        frame: pd.DataFrame,
        *,
        system_id: str,
        reference: Optional[pd.DataFrame] = None,
    ) -> CleaningResult:
        """Score ``frame`` and return it with a ``sample_weight`` column.

        Args:
            frame: Rows to score. Must carry :data:`REQUIRED_COLUMNS`.
            system_id: Which ternary system these rows belong to.
            reference: Optional rows to *fit* on when they differ from the
                rows being *scored* - the training pool, when scoring the
                test set. When ``None``, a method fits on ``frame`` itself.
                Passing the training pool here is what keeps a model-based
                cleaner from fitting a surface to the very rows it then
                judges.

        Returns:
            A :class:`CleaningResult`.
        """
        ...


# ==============================================================================
# Shared helpers
# ==============================================================================

def validate_frame(frame: pd.DataFrame, *, who: str) -> None:
    """Check the columns every cleaner needs are present.

    Raises:
        ValueError: If a required column is missing or the frame is empty.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{who}: input is missing required columns {missing}")
    if frame.empty:
        raise ValueError(f"{who}: input frame is empty")


def hard_invalid_mask(frame: pd.DataFrame) -> np.ndarray:
    """Rows no method should ever give positive weight.

    Deliberately narrow: non-finite values, negative mass fractions, and
    compositions whose two solutes alone already exceed 100 wt%. These are
    arithmetic impossibilities rather than judgement calls, so treating them
    identically across methods keeps the method comparison about the
    judgement calls.
    """
    T = pd.to_numeric(frame["temperature_C"], errors="coerce").to_numpy(dtype=np.float64)
    x = pd.to_numeric(frame["solute_1_wt_pct"], errors="coerce").to_numpy(dtype=np.float64)
    y = pd.to_numeric(frame["solute_2_wt_pct"], errors="coerce").to_numpy(dtype=np.float64)

    finite = np.isfinite(T) & np.isfinite(x) & np.isfinite(y)
    non_negative = (x >= -1e-9) & (y >= -1e-9)
    closes = (x + y) <= 100.0 + 1e-6
    return ~(finite & non_negative & closes)


def attach_status(
    frame: pd.DataFrame,
    *,
    excluded: np.ndarray,
    rule: Any,
    reason: Any,
) -> pd.DataFrame:
    """Write the verdict columns onto ``frame`` and return it.

    Every cleaner ends with this one call, so the verdict columns are always
    present, always spelled the same way, and always consistent with the
    ``sample_weight`` indicator - three things that were previously each
    method's own business and drifted.

    Args:
        frame: Frame to annotate, modified in place.
        excluded: Boolean mask, ``True`` for rows to delete.
        rule: One rule id applied to every excluded row, or a per-row
            array when several rules are in play.
        reason: One reason string for every excluded row, or a per-row
            array.

    Returns:
        The same frame, annotated.
    """
    excluded = np.asarray(excluded, dtype=bool)
    n = len(frame)

    if isinstance(rule, str):
        rules = np.where(excluded, rule, "").astype(object)
    else:
        rules = np.asarray(rule, dtype=object).copy()
        rules[~excluded] = ""
    if isinstance(reason, str):
        reasons = np.where(excluded, reason, "").astype(object)
    else:
        reasons = np.asarray(reason, dtype=object).copy()
        reasons[~excluded] = ""

    frame[STATUS_COLUMN] = np.where(excluded, STATUS_EXCLUDED, STATUS_KEPT)
    frame[RULE_COLUMN] = rules
    frame[REASON_COLUMN] = reasons
    # Indicator, not a weight - see the module docstring. Retained so code
    # written against the old continuous column still runs unchanged.
    frame["sample_weight"] = np.where(excluded, 0.0, 1.0)
    return frame


def excluded_mask(frame: pd.DataFrame) -> np.ndarray:
    """Boolean mask of excluded rows, from whichever column is present.

    Falls back to ``sample_weight <= 0`` for a table written by an earlier
    version of this package, so an archived dataset can still be read
    rather than raising on a column that did not exist yet.

    Raises:
        ValueError: If the frame carries neither column, which means it has
            not been through a cleaner at all.
    """
    if STATUS_COLUMN in frame.columns:
        return (frame[STATUS_COLUMN].astype(str) == STATUS_EXCLUDED).to_numpy()
    if "sample_weight" in frame.columns:
        logger.warning(
            "Frame has no '%s' column; falling back to sample_weight<=0. This is "
            "a pre-binary-verdict dataset.", STATUS_COLUMN,
        )
        return (
            pd.to_numeric(frame["sample_weight"], errors="coerce")
            .fillna(0.0).to_numpy(dtype=np.float64) <= 0.0
        )
    raise ValueError(
        f"Frame carries neither '{STATUS_COLUMN}' nor 'sample_weight'; it has "
        "not been through a cleaner."
    )


def robust_sigma(residual: np.ndarray, *, floor: float = 1e-3) -> float:
    """Median-absolute-deviation scale estimate, floored away from zero.

    The floor matters: a batch of near-duplicate rows can drive the MAD to
    exactly zero, after which every other row looks infinitely anomalous.
    """
    residual = np.asarray(residual, dtype=np.float64)
    residual = residual[np.isfinite(residual)]
    if len(residual) == 0:
        return floor
    mad = float(np.median(np.abs(residual - np.median(residual))))
    return max(1.4826 * mad, floor)


def huber_weights(residual: np.ndarray, sigma: float, delta: float = 1.5) -> np.ndarray:
    """Huber down-weighting: 1.0 inside ``delta*sigma``, then ``~1/|r|``.

    Continuous by construction - there is no threshold at which a row flips
    from "kept" to "discarded", which is what lets the output be used as a
    training weight without a second arbitrary cut.
    """
    residual = np.asarray(residual, dtype=np.float64)
    sigma = max(float(sigma), 1e-12)
    abs_r = np.abs(residual)
    weights = np.ones_like(abs_r)
    mask = abs_r > delta * sigma
    weights[mask] = (delta * sigma) / np.maximum(abs_r[mask], 1e-12)
    return np.clip(np.nan_to_num(weights, nan=0.0), 0.0, 1.0)


def normalise_phase(raw: Any) -> Tuple[Optional[str], bool, bool]:
    """Canonicalise a ``solid_phase_standardized`` string, for diagnostics only.

    .. warning::
        **Never call this from inside a ``Cleaner.clean()`` implementation,
        or from anything whose output becomes ``cleaning_status``.** None of
        this project's solubility models take solid phase as an input - they
        train and predict on ``temperature_C``, ``solute_1_wt_pct``, and
        ``solute_2_wt_pct`` alone - so a cleaning verdict computed from phase
        would be handing a downstream model information through the training
        set it never has access to and never earned by learning the physics
        itself. RMTS, the project's incumbent cleaner, states this exact rule
        in its own header: phase/source labels are excluded from fitting and
        may only be used for post-hoc validation. No cleaner currently
        registered in this package groups rows by phase; this function exists
        for post-hoc use only - e.g., explaining *why* a fitted residual
        pattern looks the way it does, in an analysis notebook or report,
        strictly after a verdict has already been computed without it.

    Historical tables report the same handful of phases under many
    spellings: Cyrillic annotations, ``.`` vs ``\u00b7`` as the hydrate
    separator, and non-integer hydration numbers (``3.9H2O``, ``4.02H2O``)
    that are imprecise estimates of the same standard hydrate rather than
    distinct phases. This collapses those variants for diagnostic grouping.

    Returns:
        ``(canonical_phase_or_None, is_coexistence_point, is_missing)``.
        ``canonical_phase`` is ``None`` for a missing label or a coexistence
        point (multiple phases separated by ``+``); coexistence points are
        real invariant/eutonic points, not a branch to fit smoothness to.
    """
    if pd.isna(raw):
        return None, False, True
    text = str(raw).strip()
    text = re.sub(r"\s*\(\s*(\u043c\u0435\u0442|metastable)\.?\s*\)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*\(\s*(cp|\u0441\u0440)\.?\s*\d*\s*\)", "", text, flags=re.IGNORECASE)
    text = text.replace("*", "").strip()
    is_coexistence = "+" in text
    if is_coexistence:
        return None, True, False
    if not text:
        return None, False, True

    # Separate a trailing '<separator><hydration-number>H2O' suffix from
    # everything before it, where <separator> is '.' or '\u00b7', *before*
    # doing any blanket dot-to-interpunct substitution. That order is what
    # keeps a formula that itself ends in a digit (MgSO4.7H2O: the '.'
    # sits between the '4' of MgSO4 and the '7' of the hydration count,
    # which looks exactly like a decimal point) from being confused with a
    # genuine decimal *inside* the hydration count (MgSO4.3.94H2O, where
    # '3.94' has its own internal '.').
    match = re.match(r"^(.+?)[\.\u00b7](\d+(?:\.\d+)?)H2O$", text)
    if match:
        formula_part = re.sub(r"(?<!\d)\.(?!\d)", "\u00b7", match.group(1))
        hydration = float(match.group(2))
        standard_hydrates = {0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 12}
        nearest = min(standard_hydrates, key=lambda h: abs(h - hydration))
        hydration_text = f"{nearest}" if abs(nearest - hydration) <= 0.5 else f"{hydration:g}"
        return f"{formula_part}\u00b7{hydration_text}H2O", False, False

    normalised = re.sub(r"(?<!\d)\.(?!\d)", "\u00b7", text)
    if normalised in ("H2O", "Ice", "Water"):
        return "Ice/H2O", False, False
    return (normalised or None), False, (not normalised)
