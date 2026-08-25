# -*- coding: utf-8 -*-
"""Applying the cleaning switch to one fold's fitting and validation rows.

Everything here is pure pandas and numpy, deliberately: it is the part of the
single-module ablation that decides *which rows a given arm fits on*, and that
decision is the one the whole cleaning contrast rests on. Keeping it out of
:mod:`the experiment runner` means it can be tested exhaustively in an environment
with no torch, which is where this package's test suite actually runs.

The rule, in one sentence
-------------------------

The cleaning switch removes convicted rows from **both sides** of an
already-assigned fold - the fitting rows and the validation rows - and from
nothing else.

* **Folds are assigned on the raw pool.** Both the cleaned and the raw arm see
  the same ``TemperatureFold``, so ``fold.signature()`` is identical for every
  arm and the paired per-fold comparison in the analysis is genuinely paired.
  Assigning folds separately on two differently-sized pools would produce two
  arms that are not comparable fold by fold, and nothing in the metrics would
  say so.
* **Validation is filtered by the same switch.** A row the cleaner has
  convicted is a row believed to be a bad measurement, and a bad measurement
  should not get a vote on when to stop training any more than it should enter
  the loss. This is a change from the earlier design, which left validation raw
  so that every arm chose its checkpoint against identical rows.

  The cost of the change is real and is recorded rather than argued away: the
  cleaned arm and the raw arm no longer select their checkpoints on the same
  rows, so the cleaning contrast carries a second, smaller difference alongside
  the one being measured. ``n_val_rows`` and ``validation_signature`` go on
  every record so the size of that difference is visible instead of assumed.
* **The test set is never filtered here.** It arrives already cleaned and
  frozen, from :mod:`materialize_ablation_datasets`, identical for every arm.
  Whatever cleaning does to the fit, it cannot move the yardstick.

Why the verdict travels as a column
-----------------------------------

The training pool on disk is the raw superset with ``cleaning_status``
attached rather than two separate pre-filtered tables. Two tables would mean
two different row orders, two different fold assignments, and a
``fold_signature`` mismatch that the resume guard would - correctly - refuse
to merge. One table with a verdict column keeps the positional index stable,
which is the thing the signature hashes.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: The verdict column carried by the ablation training pool. Written by the
#: cleaner, re-attached by ``materialize_ablation_datasets.py``.
STATUS_COLUMN = "cleaning_status"
STATUS_EXCLUDED = "excluded"
STATUS_KEPT = "kept"


@dataclass(frozen=True)
class CleaningApplication:
    """What the cleaning switch did to one side of one fold.

    Attributes:
        frame: The rows the arm will actually use.
        applied: Whether the switch was on. ``False`` means ``frame`` is the
            input unchanged.
        n_before: Rows before the switch.
        n_after: Rows after it.
        n_removed: How many rows the cleaning took out of this fold.
        status_column_present: Whether the pool carried a verdict at all.
            ``False`` with ``applied=True`` is an error, not a silent no-op.
        role: ``'fit'`` or ``'validation'``. Decides the field names in
            :meth:`as_record_fields`, so both sides can be merged into one
            record without colliding.
    """

    frame: pd.DataFrame
    applied: bool
    n_before: int
    n_after: int
    n_removed: int
    status_column_present: bool
    role: str = "fit"

    @property
    def removed_fraction(self) -> float:
        return self.n_removed / self.n_before if self.n_before else 0.0

    def as_record_fields(self) -> Dict[str, Any]:
        """Flat fields for the per-unit record, so a run is self-describing."""
        if self.role == "validation":
            return {
                "n_val_rows_before_cleaning": int(self.n_before),
                "n_val_rows_removed_by_cleaning": int(self.n_removed),
                "val_cleaning_removed_fraction": float(self.removed_fraction),
            }
        return {
            "cleaning_applied": bool(self.applied),
            "n_fit_rows_before_cleaning": int(self.n_before),
            "n_fit_rows_removed_by_cleaning": int(self.n_removed),
            "cleaning_removed_fraction": float(self.removed_fraction),
        }


def has_cleaning_verdict(frame: pd.DataFrame) -> bool:
    """Whether this pool carries a per-row cleaning verdict."""
    return STATUS_COLUMN in frame.columns


def excluded_mask(frame: pd.DataFrame) -> np.ndarray:
    """Boolean mask of rows the cleaner convicted.

    Raises:
        KeyError: If the frame carries no verdict column. This is raised rather
            than returning all-False, because an arm asking for cleaning on a
            pool that was never cleaned would otherwise run as the raw arm
            under the cleaned arm's name - the exact class of silent
            mislabelling this package's guards exist to prevent.
    """
    if not has_cleaning_verdict(frame):
        raise KeyError(
            f"The training pool has no '{STATUS_COLUMN}' column, so a cleaning "
            "arm cannot be run against it. Rebuild the dataset with "
            "materialize_ablation_datasets.py, which attaches the verdict "
            "without applying it."
        )
    return (frame[STATUS_COLUMN].astype(str) == STATUS_EXCLUDED).to_numpy()


def apply_cleaning(
    frame: pd.DataFrame,
    *,
    cleaning: bool,
    system_id: str = "",
    fold_idx: Optional[int] = None,
    role: str = "fit",
    min_rows: int = 12,
) -> CleaningApplication:
    """Return the rows this arm uses on one side of one fold.

    Called twice per fold on a cleaning arm - once for the fitting rows and
    once for the validation rows - with the same verdict column and the same
    rule. The verdict itself is not recomputed here; it was attached to the
    pool by the cleaner and this function only decides whether to honour it.

    Args:
        frame: This fold's rows for one side, taken from the raw pool.
        cleaning: The arm's cleaning switch.
        system_id: For the log line only.
        fold_idx: For the log line only.
        role: ``'fit'`` or ``'validation'``, carried into the result so the
            two calls write different record fields.
        min_rows: Refuse to hand back a side too small to be usable. The
            fitting default is 12; a validation fold is a fraction of the pool
            and the caller passes a smaller floor.

    Returns:
        A :class:`CleaningApplication`. When ``cleaning`` is ``False`` the
        frame is returned untouched and ``n_removed`` is zero.

    Raises:
        KeyError: If ``cleaning`` is on and the pool carries no verdict.
        ValueError: If ``role`` is unknown, or cleaning would leave fewer than
            ``min_rows`` rows.
    """
    if role not in ("fit", "validation"):
        raise ValueError(f"role must be 'fit' or 'validation', got '{role}'")

    n_before = int(len(frame))
    present = has_cleaning_verdict(frame)

    if not cleaning:
        return CleaningApplication(
            frame=frame,
            applied=False,
            n_before=n_before,
            n_after=n_before,
            n_removed=0,
            status_column_present=present,
            role=role,
        )

    excluded = excluded_mask(frame)
    kept_frame = frame.loc[~excluded].reset_index(drop=True)
    n_after = int(len(kept_frame))
    if n_after < min_rows:
        raise ValueError(
            f"{system_id or 'system'} fold {fold_idx}: cleaning left {n_after} "
            f"{role} rows out of {n_before}, below the {min_rows}-row floor. "
            "That is a broken threshold, not a clean fold."
        )

    logger.info(
        "%s fold %s: cleaning removed %d of %d %s rows (%.1f%%)",
        system_id or "system", fold_idx, n_before - n_after, n_before, role,
        100.0 * (n_before - n_after) / max(n_before, 1),
    )
    return CleaningApplication(
        frame=kept_frame,
        applied=True,
        n_before=n_before,
        n_after=n_after,
        n_removed=n_before - n_after,
        status_column_present=present,
        role=role,
    )


def _row_signature(frame: pd.DataFrame, *, cleaning: bool, role: str) -> str:
    """Content hash of one side's rows.""" 
    if "row_id" in frame.columns:
        keys = [str(v) for v in frame["row_id"].tolist()]
    else:
        keys = [str(i) for i in range(len(frame))]
    payload = "|".join(
        [role, "cleaned" if cleaning else "raw", str(len(frame)), ",".join(keys)]
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def fit_signature(frame: pd.DataFrame, *, cleaning: bool) -> str:
    """Content hash of the rows actually fitted on.

    ``fold_signature`` answers "was this the same split?" and stays constant
    across the cleaning contrast by design. This answers the different
    question "was this the same training data?", which the cleaning switch
    does change. Both go on every record: the analysis pairs on the first and
    reports the second, so an arm cannot be silently trained on a different
    table than its label claims.

    Falls back to the row order when ``row_id`` is absent, which keeps the
    function usable on a synthetic frame in a test.
    """
    return _row_signature(frame, cleaning=cleaning, role="fit")


def validation_signature(frame: pd.DataFrame, *, cleaning: bool) -> str:
    """Content hash of the rows the checkpoint was selected against.

    The counterpart to :func:`fit_signature`. Cleaning now filters validation
    as well, so "which rows chose the checkpoint?" is a question with two
    different answers across the cleaning contrast, and the record has to be
    able to answer it. The ``role`` prefix keeps the two hashes distinct even
    when a fold's two sides happen to hold identical row ids.
    """
    return _row_signature(frame, cleaning=cleaning, role="validation")


def describe_pool(frame: pd.DataFrame) -> Dict[str, Any]:
    """Counts for the run manifest, so the pool a run used is recoverable."""
    present = has_cleaning_verdict(frame)
    n_excluded = int(excluded_mask(frame).sum()) if present else 0
    return {
        "n_rows": int(len(frame)),
        "carries_cleaning_verdict": present,
        "n_marked_excluded": n_excluded,
        "n_after_cleaning": int(len(frame)) - n_excluded,
    }


__all__ = [
    "CleaningApplication",
    "STATUS_COLUMN",
    "STATUS_EXCLUDED",
    "STATUS_KEPT",
    "apply_cleaning",
    "describe_pool",
    "excluded_mask",
    "fit_signature",
    "has_cleaning_verdict",
    "validation_signature",
]
