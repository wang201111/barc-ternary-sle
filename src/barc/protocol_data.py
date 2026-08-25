# -*- coding: utf-8 -*-
"""Protocol-level data assembly for the v6 ablation study.

This module is deliberately free of any ``torch`` dependency so that the data
plumbing (splits, folds, leakage guards, coverage bookkeeping) can be audited
without a GPU stack.

Evaluation protocol
-------------------
* The **training pool** is the low-temperature protocol split that RMTS was
  fitted on (``training_reliability_scores.csv``).
* The **test set** is the untouched high-temperature split
  (``untouched_nontraining_records.csv``). It is never cleaned, never used for
  model selection and never used for fitting boundary models.
* Model selection inside the training pool uses **temperature-grouped folds**
  (whole isotherms are held out), not random row splits: a random split leaks
  neighbouring points of the same isotherm into the validation set and makes
  every arm look better than it is under the extrapolation protocol.

Boundary-leakage guard
----------------------
Rows with ``solute_1_wt_pct == 0`` or ``solute_2_wt_pct == 0`` lie *on* the
binary boundaries that LDPC anchors to. If the boundary teacher is fitted from
those same rows, keeping them in the metric sets would let LDPC score against
its own training data. ``boundary_row_mask`` marks them so callers can exclude
them whenever ``boundary_source == 'ternary_edge'``.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Columns that must be present in every protocol frame.
REQUIRED_COLUMNS: Tuple[str, ...] = (
    "row_id",
    "temperature_C",
    "solute_1_wt_pct",
    "solute_2_wt_pct",
)

# Zero-composition tolerance in wt%; anything at or below this sits on a
# binary boundary for practical purposes.
BOUNDARY_TOLERANCE_WT_PCT: float = 1e-9


# ==============================================================================
# System registry
# ==============================================================================

@dataclass(frozen=True)
class SystemSpec:
    """Static description of one ternary system.

    Attributes:
        system_id: Directory / file stem used by the RMTS v5 outputs.
        input_solute: Name of ``solute_1`` (the model input composition axis).
        output_solute: Name of ``solute_2`` (the regression target).
        input_binary_model: Filename of the pretrained binary predictor for the
            input solute, or ``None`` when no independent binary model exists.
        output_binary_model: Same for the output solute.
        input_binary_raw: Filename of the raw binary dataset for the input
            solute, or ``None``.
        output_binary_raw: Same for the output solute.
        binary_T_min / binary_T_max: Declared temperature support of the
            independent binary data. These are fallbacks only: the window
            actually used is the intersection of what the two loaded teachers
            report, so adding a wider binary dataset widens the window without
            touching this registry.
        split_temperature_C: The protocol split point. Rows at or below it are
            the low-temperature training pool; everything above is the untouched
            high-temperature test set. This reproduces the split shipped with
            the framework rather than re-deriving one.
        test_temperature_max_C: Upper temperature bound of the reported test
            set, or ``None`` for no bound. Rows above it are removed from the
            test set entirely and never scored.

            This exists because a test set can reach temperatures at which the
            system is no longer the same physical object. In ``KCl_NaCl_H2O``
            the measured rows run to 637 C, but past roughly 200 C the water
            fraction collapses (12.5 wt% at 637 C, 6.5 wt% at 594 C): those
            points are a molten-salt eutectic, not a saturated aqueous
            solution. Both binary teachers also stop having data there
            (KCl-H2O ends at 200 C, NaCl-H2O at 220 C), so the LDPC anchor
            would be extrapolating the very curve it is supposed to anchor to.
            The cap is applied once, here, so every arm, fold and figure scores
            the same rows; it is recorded in the run manifest rather than being
            a quiet filter inside one script.
    """

    system_id: str
    input_solute: str
    output_solute: str
    input_binary_model: Optional[str]
    output_binary_model: Optional[str]
    input_binary_raw: Optional[str]
    output_binary_raw: Optional[str]
    binary_T_min: float
    binary_T_max: float
    split_temperature_C: float
    test_temperature_max_C: Optional[float] = None
    #: Whether ``split_temperature_C`` deliberately differs from the
    #: ``protocol_split`` column shipped in the stage-1 tables.
    #:
    #: That column records the split the upstream RMTS stage used. Normally the
    #: registry must reproduce it exactly, and any disagreement is a bug that
    #: gets raised - a threshold that quietly differs from the one the stage-1
    #: reliability figures were computed under would mean the two refer to
    #: different training pools.
    #:
    #: Setting this to ``True`` says "the disagreement is the point": the study
    #: has chosen a different split for a stated scientific reason. The check
    #: then reports how many rows moved instead of raising, so the deviation is
    #: visible in the log and in the manifest rather than either crashing the
    #: run or passing unnoticed. It is deliberately a per-system declaration
    #: and not a global flag: silencing the guard everywhere to accommodate one
    #: system would remove it from the systems that still need it.
    split_overrides_shipped_protocol: bool = False


SYSTEM_REGISTRY: Dict[str, SystemSpec] = {
    "KCl_MgCl2_H2O": SystemSpec(
        system_id="KCl_MgCl2_H2O",
        input_solute="KCl",
        output_solute="MgCl2",
        input_binary_model="KCl_H2O.pth",
        output_binary_model="MgCl2_H2O.pth",
        input_binary_raw="KCl_H2O.xlsx",
        output_binary_raw="MgCl2_H2O.xlsx",
        binary_T_min=-33.6,
        binary_T_max=200.0,
        split_temperature_C=100.0,
    ),
    "KCl_NaCl_H2O": SystemSpec(
        system_id="KCl_NaCl_H2O",
        input_solute="KCl",
        output_solute="NaCl",
        input_binary_model="KCl_H2O.pth",
        output_binary_model="NaCl_H2O.pth",
        input_binary_raw="KCl_H2O.xlsx",
        output_binary_raw="NaCl_H2O.xlsx",
        binary_T_min=-22.0,
        binary_T_max=200.0,
        split_temperature_C=50.0,
        # Rows above 200 C are dropped: see SystemSpec.test_temperature_max_C.
        test_temperature_max_C=200.0,
    ),
    "MgCl2_MgSO4_H2O": SystemSpec(
        system_id="MgCl2_MgSO4_H2O",
        input_solute="MgCl2",
        output_solute="MgSO4",
        input_binary_model="MgCl2_H2O.pth",
        output_binary_model="MgSO4_H2O.pth",
        input_binary_raw="MgCl2_H2O.xlsx",
        output_binary_raw="MgSO4_H2O.xlsx",
        # Fallback bounds only. The real window comes from the loaded MgSO4-H2O
        # dataset, so dropping a wider file in place widens it automatically.
        binary_T_min=-33.6,
        binary_T_max=200.0,
        # v13: stays at 50 C, so the solid-phase transition falls inside the
        # test segment and the test is an extrapolation through it. This is a
        # deliberate override of the shipped stage-1 protocol (which splits at
        # 100 C), declared via split_overrides_shipped_protocol=True and
        # reported with its row count at load time. All MgCl2-MgSO4 numbers are
        # produced at 50 C (training pool 670 rows, frozen test set 254 rows
        # over 52.6-193 C). The sensitivity of this system to where the line is
        # drawn (sigma = 0.18 over a +-10 C window) is reported as a +-10 C
        # sensitivity check in the SI, not by moving the line.
        split_temperature_C=50.0,
        split_overrides_shipped_protocol=True,
    ),
}

ALL_SYSTEMS: Tuple[str, ...] = tuple(SYSTEM_REGISTRY)


def get_system_spec(system_id: str) -> SystemSpec:
    """Look up a system specification.

    Args:
        system_id: System identifier.

    Returns:
        The matching :class:`SystemSpec`.

    Raises:
        KeyError: If the system is unknown.
    """
    if system_id not in SYSTEM_REGISTRY:
        raise KeyError(
            f"Unknown system '{system_id}'. Known systems: {sorted(SYSTEM_REGISTRY)}"
        )
    return SYSTEM_REGISTRY[system_id]


# ==============================================================================
# Frame loading
# ==============================================================================

def _validate_frame(frame: pd.DataFrame, origin: Path) -> pd.DataFrame:
    """Coerce numeric columns and fail loudly on a malformed protocol frame."""
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{origin} is missing required columns: {missing}")

    work = frame.copy()
    for column in ("temperature_C", "solute_1_wt_pct", "solute_2_wt_pct"):
        work[column] = pd.to_numeric(work[column], errors="coerce")

    n_before = len(work)
    work = work.dropna(subset=["temperature_C", "solute_1_wt_pct", "solute_2_wt_pct"])
    if len(work) < n_before:
        logger.warning(
            "%s: dropped %d rows with non-finite T/composition",
            origin.name,
            n_before - len(work),
        )
    if work.empty:
        raise ValueError(f"{origin} contains no usable rows after coercion")
    return work.reset_index(drop=True)


VERIFIED_MASTER_TEMPLATE: str = "verified_systems_master_{system_id}.csv"


def split_by_temperature(
    frame: pd.DataFrame,
    split_temperature_C: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the protocol split: low-temperature training, high-temperature test.

    Rows at or below the threshold form the training pool; everything above is
    the untouched test set. This is the same rule the framework used to produce
    its ``*_low_temp`` / ``*_high_temp`` tables, expressed once so that a new
    data drop is split the same way without a hand-maintained manifest.

    Args:
        frame: The full verified system table.
        split_temperature_C: Protocol split point in degrees Celsius.

    Returns:
        Tuple ``(train_frame, test_frame)``.

    Raises:
        ValueError: If either side of the split is empty.
    """
    T = frame["temperature_C"].to_numpy(dtype=np.float64)
    train = frame.loc[T <= split_temperature_C].reset_index(drop=True)
    test = frame.loc[T > split_temperature_C].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError(
            f"Splitting at {split_temperature_C} C leaves "
            f"{len(train)} training and {len(test)} test rows"
        )
    return train, test


def _verify_against_shipped_split(
    frame: pd.DataFrame,
    train: pd.DataFrame,
    system_id: str,
) -> Optional[Dict[str, int]]:
    """Cross-check the threshold split against a shipped ``protocol_split`` column.

    Returns ``None`` when the column is absent. When it is present, a
    disagreement is raised rather than logged: a split that quietly differs from
    the one the RMTS stage used would make the stage-1 figures and the ablation
    refer to different training pools.

    The exception is a system whose spec sets
    ``split_overrides_shipped_protocol``. There the disagreement is the
    deliberate content of the study, so it is counted and returned instead of
    raised - and it is still counted, because "we meant to move the line" and
    "we moved it by 222 rows" are different facts and the second one belongs in
    the manifest.

    Returns:
        ``None`` when there is no shipped column; otherwise a dict with the
        row counts, including ``n_moved`` and ``override_declared``.

    Raises:
        ValueError: If the two definitions disagree and the spec does not
            declare the override.
    """
    if "protocol_split" not in frame.columns:
        return None

    shipped_train = set(
        frame.loc[frame["protocol_split"].astype(str) == "train", "row_id"]
    )
    derived_train = set(train["row_id"])
    only_shipped = shipped_train - derived_train
    only_derived = derived_train - shipped_train
    n_moved = len(only_shipped) + len(only_derived)
    declared = bool(
        getattr(get_system_spec(system_id), "split_overrides_shipped_protocol", False)
    )
    if n_moved and not declared:
        raise ValueError(
            f"{system_id}: the temperature threshold disagrees with the shipped "
            f"protocol_split on {n_moved} rows "
            f"({len(only_shipped)} shipped-only, {len(only_derived)} derived-only). "
            "Either fix split_temperature_C in SYSTEM_REGISTRY, or - if the "
            "move is intended - declare it there with "
            "split_overrides_shipped_protocol=True and say why."
        )
    if n_moved:
        logger.warning(
            "%s: the registry splits at %.1f C, %d rows away from the shipped "
            "protocol_split (%d shipped-train now test, %d the other way). This "
            "is declared in SYSTEM_REGISTRY and is deliberate.",
            system_id,
            get_system_spec(system_id).split_temperature_C,
            n_moved,
            len(only_shipped),
            len(only_derived),
        )
    return {
        "n_checked": len(frame),
        "n_train": len(derived_train),
        "n_moved": n_moved,
        "override_declared": declared,
    }


def load_verified_master(
    verified_dir: Path,
    system_id: str,
) -> pd.DataFrame:
    """Load one verified system master table.

    Args:
        verified_dir: Directory holding
            ``verified_systems_master_<system_id>.csv``.
        system_id: System identifier.

    Returns:
        The validated frame.

    Raises:
        FileNotFoundError: If the master table is absent.
    """
    path = Path(verified_dir) / VERIFIED_MASTER_TEMPLATE.format(system_id=system_id)
    if not path.exists():
        raise FileNotFoundError(f"Verified master table not found: {path}")
    return _validate_frame(pd.read_csv(path), path)


def _load_from_rmts_outputs(
    rmts_data_dir: Path,
    system_id: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct the full table from the stage-1 output tables."""
    system_dir = Path(rmts_data_dir) / system_id
    train_path = system_dir / "training_reliability_scores.csv"
    test_path = system_dir / "untouched_nontraining_records.csv"
    for path in (train_path, test_path):
        if not path.exists():
            raise FileNotFoundError(f"Protocol table not found: {path}")
    train = _validate_frame(pd.read_csv(train_path), train_path)
    test = _validate_frame(pd.read_csv(test_path), test_path)
    return train, test


def apply_test_temperature_cap(
    test_frame: pd.DataFrame,
    spec: SystemSpec,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Drop test rows above ``spec.test_temperature_max_C``.

    Returns the trimmed frame plus a report that callers write into the run
    manifest. Dropping is deliberate and global: the alternative - scoring
    those rows in some arms and not others, or excluding them only in the
    figures - would make the arms incomparable, which is the failure mode this
    whole protocol layer exists to prevent.

    Args:
        test_frame: The untouched high-temperature test set.
        spec: System specification carrying the cap.

    Returns:
        Tuple ``(capped_frame, report)``. ``report`` always has the same keys so
        it can be written to a manifest unconditionally.

    Raises:
        ValueError: If the cap removes every test row, or if it is at or below
            the protocol split point (which would leave no extrapolation gap).
    """
    cap = spec.test_temperature_max_C
    report: Dict[str, Any] = {
        "cap_C": float(cap) if cap is not None else None,
        "n_before": int(len(test_frame)),
        "n_dropped": 0,
        "n_after": int(len(test_frame)),
        "dropped_T_min": float("nan"),
        "dropped_T_max": float("nan"),
    }
    if cap is None:
        return test_frame, report

    if float(cap) <= float(spec.split_temperature_C):
        raise ValueError(
            f"{spec.system_id}: test_temperature_max_C={cap} is not above the "
            f"protocol split point {spec.split_temperature_C}; that leaves no "
            "test set."
        )

    T = test_frame["temperature_C"].to_numpy(dtype=np.float64)
    keep = T <= float(cap)
    dropped = test_frame.loc[~keep]
    if not dropped.empty:
        report["dropped_T_min"] = float(dropped["temperature_C"].min())
        report["dropped_T_max"] = float(dropped["temperature_C"].max())
    report["n_dropped"] = int((~keep).sum())

    capped = test_frame.loc[keep].reset_index(drop=True)
    if capped.empty:
        raise ValueError(
            f"{spec.system_id}: capping the test set at {cap} C removes every "
            f"one of its {len(test_frame)} rows."
        )
    report["n_after"] = int(len(capped))
    return capped, report


def load_protocol_frames(
    rmts_data_dir: Path,
    system_id: str,
    *,
    verified_dir: Optional[Path] = None,
    source: str = "auto",
    with_cap_report: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the training pool and the untouched high-temperature test set.

    Two sources are supported and they must agree:

    ``verified_master``
        The single verified system table, split here by the protocol
        temperature threshold. This is the primary source.

    ``rmts_outputs``
        The two tables emitted by the RMTS stage, already split. Used when the
        verified masters are not on hand, and as the cross-check for the
        threshold rule when they are.

    Args:
        rmts_data_dir: Directory of the stage-1 outputs.
        system_id: System identifier.
        verified_dir: Directory of the verified master tables.
        source: ``'auto'``, ``'verified_master'`` or ``'rmts_outputs'``.

    Returns:
        Tuple ``(train_frame, test_frame)``.

    Raises:
        ValueError: On an unknown source, overlapping splits, or a threshold
            that contradicts a shipped ``protocol_split`` column.
        FileNotFoundError: If the requested source is unavailable.
    """
    if source not in ("auto", "verified_master", "rmts_outputs"):
        raise ValueError(f"Unknown source '{source}'")

    spec = get_system_spec(system_id)
    master_path = (
        Path(verified_dir) / VERIFIED_MASTER_TEMPLATE.format(system_id=system_id)
        if verified_dir is not None
        else None
    )
    use_master = source == "verified_master" or (
        source == "auto" and master_path is not None and master_path.exists()
    )

    if use_master:
        if verified_dir is None:
            raise FileNotFoundError(
                "source='verified_master' requires --verified-dir to be set"
            )
        full = load_verified_master(verified_dir, system_id)
        train, test = split_by_temperature(full, spec.split_temperature_C)
        checked = _verify_against_shipped_split(full, train, system_id)
        origin = f"verified_master (split at {spec.split_temperature_C} C)"
        if checked and not checked["n_moved"]:
            logger.info(
                "%s: threshold split agrees with the shipped protocol_split on all "
                "%d rows",
                system_id,
                checked["n_checked"],
            )
    else:
        train, test = _load_from_rmts_outputs(rmts_data_dir, system_id)
        origin = "rmts_outputs"
        boundary = float(train["temperature_C"].max())
        if boundary > spec.split_temperature_C + 1e-6:
            # This used to be a warning, and a warning is not enough. The
            # tables on disk are already split; nothing downstream re-splits
            # them. So a registry that says 50 C against a pool that reaches
            # 100 C does not run a 50 C study with a stale note attached - it
            # runs the 100 C study while every table, figure and manifest
            # reports 50 C. That is a protocol failure that no metric reveals,
            # which is exactly the class of failure this package refuses
            # loudly rather than logs.
            raise ValueError(
                f"{system_id}: the training pool on disk reaches "
                f"{boundary:.1f} C, but the registry declares a "
                f"{spec.split_temperature_C:.1f} C split point. The shipped "
                "tables were materialized under a different threshold and "
                "nothing downstream re-splits them, so this run would train on "
                "rows the protocol assigns to the test set. Rebuild first:\n"
                "    python materialize_cleaned_datasets.py\n"
                "    python materialize_ablation_datasets.py\n"
                "Both read split_temperature_C from SYSTEM_REGISTRY, so they "
                "regenerate the split this registry describes."
            )
        if abs(boundary - spec.split_temperature_C) > 1e-6:
            # The pool stops short of the declared split point. Not an error -
            # it just means no measurement exists in the top slice of the
            # training range - but worth saying, because it changes how far the
            # extrapolation gap actually is.
            logger.warning(
                "%s: the training pool tops out at %.1f C, below the declared "
                "%.1f C split point, so the extrapolation gap is wider than the "
                "registry suggests.",
                system_id,
                boundary,
                spec.split_temperature_C,
            )

    test, cap_report = apply_test_temperature_cap(test, spec)
    if cap_report["n_dropped"]:
        logger.warning(
            "%s: dropped %d test rows above %.1f C (T %.1f..%.1f C). %d rows remain. "
            "Reason: outside the aqueous regime and outside both binary teachers' "
            "data support.",
            system_id,
            cap_report["n_dropped"],
            cap_report["cap_C"],
            cap_report["dropped_T_min"],
            cap_report["dropped_T_max"],
            len(test),
        )

    overlap = set(train["row_id"]) & set(test["row_id"])
    if overlap:
        raise ValueError(
            f"{system_id}: {len(overlap)} row_id values appear in both the "
            "training pool and the untouched test set."
        )
    if float(test["temperature_C"].min()) <= float(train["temperature_C"].max()):
        raise ValueError(
            f"{system_id}: the split is not a strict temperature extrapolation "
            f"(test starts at {float(test['temperature_C'].min()):.1f} C, training "
            f"reaches {float(train['temperature_C'].max()):.1f} C)."
        )

    logger.info(
        "%s [%s]: train=%d rows (T %.1f..%.1f C), test=%d rows (T %.1f..%.1f C)",
        system_id,
        origin,
        len(train),
        float(train["temperature_C"].min()),
        float(train["temperature_C"].max()),
        len(test),
        float(test["temperature_C"].min()),
        float(test["temperature_C"].max()),
    )
    if with_cap_report:
        return train, test, cap_report
    return train, test


# ==============================================================================
# Array views
# ==============================================================================

def frame_to_xy(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(X, y)`` with ``X = [T, w_input]`` and ``y = w_output``."""
    X = frame[["temperature_C", "solute_1_wt_pct"]].to_numpy(dtype=np.float64)
    y = frame["solute_2_wt_pct"].to_numpy(dtype=np.float64)
    return X, y


def frame_reliability(
    frame: pd.DataFrame,
    *,
    floor: float = 0.0,
    equal_weights: bool = False,
) -> np.ndarray:
    """Return per-row RMTS reliability weights.

    Args:
        frame: Protocol frame carrying ``rmts_reliability``.
        floor: Lower clip applied to the weights. A small positive floor keeps
            heavily down-weighted rows from vanishing entirely.
        equal_weights: When ``True``, return all-ones (used by arm A0).

    Returns:
        Weight array of shape ``[n_rows]``, normalised to mean 1.

    Raises:
        ValueError: If reliability is required but absent or non-finite.
    """
    if equal_weights:
        return np.ones(len(frame), dtype=np.float64)

    if "rmts_reliability" not in frame.columns:
        raise ValueError(
            "Frame has no 'rmts_reliability' column. Reliability weights are "
            "normally produced by the per-fold RMTS refit; this helper only "
            "reads a precomputed column."
        )

    weights = frame["rmts_reliability"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(weights)):
        raise ValueError("Non-finite RMTS reliability values encountered")
    weights = np.clip(weights, floor, None)
    mean = float(np.mean(weights))
    if mean <= 0.0:
        raise ValueError("RMTS reliability weights sum to zero")
    return weights / mean


# ==============================================================================
# Boundary rows and temperature windows
# ==============================================================================

def boundary_row_mask(
    frame: pd.DataFrame,
    tolerance: float = BOUNDARY_TOLERANCE_WT_PCT,
) -> np.ndarray:
    """Boolean mask marking rows that sit on a binary boundary."""
    w_in = frame["solute_1_wt_pct"].to_numpy(dtype=np.float64)
    w_out = frame["solute_2_wt_pct"].to_numpy(dtype=np.float64)
    return (w_in <= tolerance) | (w_out <= tolerance)


def temperature_window_mask(
    frame: pd.DataFrame,
    T_min: float,
    T_max: float,
) -> np.ndarray:
    """Boolean mask for rows inside the boundary-teacher temperature support."""
    T = frame["temperature_C"].to_numpy(dtype=np.float64)
    return (T >= T_min) & (T <= T_max)


@dataclass
class EvaluationSets:
    """The three nested test views reported for every arm.

    Attributes:
        full: The complete untouched test set. Honest headline number, but
            includes temperatures where the binary teacher itself extrapolates.
        in_window: Test rows inside the binary-teacher temperature support.
            This is the window in which the LDPC claim is actually defensible.
        interior: ``in_window`` minus the binary-boundary rows. Required
            whenever the boundary teacher was fitted from ternary edge rows.
        ldpc_feasible: ``False`` when the boundary teachers do not reach the
            test temperatures at all. The arms that use LDPC are then not
            merely worse, they are undefined, and reporting a number for them
            would be reporting the teacher's flat extrapolation.
        infeasibility_reason: Human-readable explanation when not feasible.
    """

    full: pd.DataFrame
    in_window: pd.DataFrame
    interior: pd.DataFrame
    n_dropped_outside_window: int
    n_dropped_boundary_rows: int
    ldpc_feasible: bool = True
    infeasibility_reason: str = ""


def build_evaluation_sets(
    test_frame: pd.DataFrame,
    spec: SystemSpec,
    *,
    tolerance: float = BOUNDARY_TOLERANCE_WT_PCT,
    exclude_boundary_rows: bool = False,
) -> EvaluationSets:
    """Split the untouched test set into the three reporting views.

    ``exclude_boundary_rows`` defaults to ``False``: the headline metric is
    scored on every untouched test row. Dropping rows because one arm might do
    unusually well on them is a thumb on the scale, and the comparison is
    already protected by every arm being scored on exactly the same rows.

    It should be set ``True`` only when the boundary teacher was fitted from
    ternary edge rows (``BoundaryTeachers.requires_boundary_row_exclusion``),
    because then LDPC would literally be scored against its own fitting data.
    With independent binary datasets for both solutes that does not arise.

    Note that independence is about the *fitting route*, not about the numbers:
    a ternary row at ``w_solute_2 = 0`` is physically a binary measurement, so
    it can coincide with a point in the independent binary dataset. Those rows
    are kept and flagged (``boundary_row``) rather than deleted, so the effect
    can be quantified on request instead of being pre-empted by a deletion.

    When no test row survives the boundary-support window, the LDPC arms are
    marked infeasible rather than silently scored against a teacher that is
    holding its end value flat across the whole test range. The non-LDPC arms
    remain perfectly well defined on that system, so the views fall back to the
    window-free split and the run continues with the flag recorded.
    """
    window = temperature_window_mask(test_frame, spec.binary_T_min, spec.binary_T_max)
    in_window = test_frame.loc[window].reset_index(drop=True)
    edge_in_window = boundary_row_mask(in_window, tolerance=tolerance)
    if not exclude_boundary_rows:
        edge_in_window = np.zeros(len(in_window), dtype=bool)
    interior = in_window.loc[~edge_in_window].reset_index(drop=True)

    if not interior.empty:
        return EvaluationSets(
            full=test_frame.reset_index(drop=True),
            in_window=in_window,
            interior=interior,
            n_dropped_outside_window=int(np.sum(~window)),
            n_dropped_boundary_rows=int(np.sum(edge_in_window)),
        )

    reason = (
        f"{spec.system_id}: the boundary teachers support "
        f"[{spec.binary_T_min:.1f}, {spec.binary_T_max:.1f}] C but the untouched "
        f"test set spans [{float(test_frame['temperature_C'].min()):.1f}, "
        f"{float(test_frame['temperature_C'].max()):.1f}] C, so no test row has a "
        "valid boundary anchor. LDPC arms are undefined on this system."
    )
    logger.error(reason)

    edge_full = boundary_row_mask(test_frame, tolerance=tolerance)
    if not exclude_boundary_rows:
        edge_full = np.zeros(len(test_frame), dtype=bool)
    fallback_interior = test_frame.loc[~edge_full].reset_index(drop=True)
    if fallback_interior.empty:
        raise ValueError(
            f"{spec.system_id}: every untouched test row sits on a binary "
            "boundary; there is nothing left to score."
        )

    return EvaluationSets(
        full=test_frame.reset_index(drop=True),
        in_window=test_frame.reset_index(drop=True),
        interior=fallback_interior,
        n_dropped_outside_window=0,
        n_dropped_boundary_rows=int(np.sum(edge_full)),
        ldpc_feasible=False,
        infeasibility_reason=reason,
    )


# ==============================================================================
# Temperature-grouped folds
# ==============================================================================

@dataclass
class TemperatureFold:
    """One temperature-grouped cross-validation fold.

    Attributes:
        fold_idx: Zero-based fold index.
        held_temperatures: Isotherms assigned to validation.
        train_index: Positional indices of the fitting rows.
        val_index: Positional indices of the validation rows.
    """

    fold_idx: int
    held_temperatures: np.ndarray
    train_index: np.ndarray
    val_index: np.ndarray
    scheme: str = "grouped_strided"
    regime: str = "interpolation"
    n_train: int = field(init=False)
    n_val: int = field(init=False)

    def __post_init__(self) -> None:
        self.n_train = int(len(self.train_index))
        self.n_val = int(len(self.val_index))
        if self.regime not in ("interpolation", "extrapolation"):
            raise ValueError(
                f"regime must be 'interpolation' or 'extrapolation', got '{self.regime}'"
            )

    def signature(self) -> str:
        """A short content hash of this fold's exact validation membership.

        Written into every record so that a resumed run can tell whether an
        existing unit was produced under *this* split or a different one. Two
        runs that disagree about which rows are held out are not resumable into
        one table, and the failure is silent otherwise: the resume key
        ``(system, arm, fold, seed)`` matches perfectly well across a smoke test
        and a full run even when the smoke test used a different ``n_folds``.

        The hash covers the scheme, the fold index and both index arrays, so a
        run that changes the number of folds, the fold seed, the scheme, or the
        underlying row order produces a different signature.
        """
        payload = "|".join(
            [
                self.scheme,
                self.regime,
                str(int(self.fold_idx)),
                ",".join(str(int(i)) for i in np.asarray(self.train_index).ravel()),
                ",".join(str(int(i)) for i in np.asarray(self.val_index).ravel()),
            ]
        )
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def make_temperature_folds(
    frame: pd.DataFrame,
    n_folds: int = 5,
    *,
    keep_extreme_isotherms_in_train: bool = True,
    min_val_rows: int = 8,
) -> List[TemperatureFold]:
    """Build temperature-grouped folds over the training pool.

    Whole isotherms are assigned to validation, so a fold never sees a
    neighbouring point of the isotherm it is scored on. The lowest and highest
    isotherms are kept in the fitting set by default: holding them out turns an
    interpolation fold into a second extrapolation problem and makes fold
    variance dominated by two temperatures.

    Args:
        frame: Training pool frame.
        n_folds: Requested number of folds.
        keep_extreme_isotherms_in_train: Keep the minimum and maximum isotherm
            in every fitting set.
        min_val_rows: Minimum rows a fold must hold out to be usable.

    Returns:
        List of :class:`TemperatureFold`.

    Raises:
        ValueError: If the pool has too few isotherms to form the folds.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    temperatures = np.sort(frame["temperature_C"].unique())
    if len(temperatures) < n_folds + 2:
        raise ValueError(
            f"Need at least {n_folds + 2} distinct isotherms for {n_folds} folds, "
            f"found {len(temperatures)}"
        )

    pool = temperatures[1:-1] if keep_extreme_isotherms_in_train else temperatures
    # Strided assignment spreads each fold across the whole temperature range
    # instead of handing one fold a single contiguous block.
    groups = [pool[i::n_folds] for i in range(n_folds)]

    all_T = frame["temperature_C"].to_numpy(dtype=np.float64)
    folds: List[TemperatureFold] = []
    for fold_idx, held in enumerate(groups):
        if len(held) == 0:
            continue
        val_mask = np.isin(all_T, held)
        n_val = int(np.sum(val_mask))
        if n_val < min_val_rows:
            raise ValueError(
                f"Fold {fold_idx} holds out only {n_val} rows (< {min_val_rows}); "
                "reduce n_folds."
            )
        folds.append(
            TemperatureFold(
                fold_idx=fold_idx,
                held_temperatures=np.asarray(held, dtype=np.float64),
                train_index=np.flatnonzero(~val_mask),
                val_index=np.flatnonzero(val_mask),
                scheme="grouped_strided",
                regime="interpolation",
            )
        )

    if len(folds) < 2:
        raise ValueError("Fewer than two usable temperature folds were produced")
    return folds


def make_balanced_temperature_folds(
    frame: pd.DataFrame,
    n_folds: int = 5,
    *,
    keep_extreme_isotherms_in_train: bool = True,
    min_val_rows: int = 8,
    pin_oversized_isotherms: bool = True,
) -> List[TemperatureFold]:
    """Temperature-grouped folds balanced by **row count**, not isotherm count.

    :func:`make_temperature_folds` spreads isotherms evenly by index, which is
    only the same thing as spreading the data evenly when isotherms carry
    comparable numbers of rows. They do not: on ``MgCl2_MgSO4_H2O`` the 25 C
    isotherm alone is 38% of the training pool, so the strided assignment
    produces validation sets ranging from 26 to 385 rows. A checkpoint chosen by
    validation R-squared on 26 rows is chosen by noise, and an unweighted mean
    over folds of that size is not interpretable.

    This variant keeps the grouping (whole isotherms are held out) and changes
    only the balancing rule: isotherms are assigned largest-first to whichever
    fold currently holds the fewest rows. Ties break towards the fold whose
    held-out temperatures are furthest from the isotherm being placed, which
    keeps each fold spread across the temperature range.

    One isotherm can still wreck the balance on its own. On
    ``MgCl2_MgSO4_H2O`` the 25 C isotherm is 335 rows, 38% of the pool: whichever
    fold holds it out trains on 30% less data than the others, so that fold's
    model is weaker for a reason that has nothing to do with the arm being
    tested. ``pin_oversized_isotherms`` keeps any isotherm larger than an even
    fold's share permanently in the fitting set. It is then never scored on,
    which is an acceptable price now that the validation folds only select
    checkpoints and cast no vote - and it is the only way to make every fold's
    fitting set the same size.

    Args:
        frame: Training pool frame.
        n_folds: Requested number of folds.
        keep_extreme_isotherms_in_train: Keep the minimum and maximum isotherm
            in every fitting set.
        min_val_rows: Minimum rows a fold must hold out to be usable.
        pin_oversized_isotherms: Keep isotherms holding more than ``1/n_folds``
            of the pool in every fitting set.

    Returns:
        List of :class:`TemperatureFold`, still an *interpolation* protocol.

    Raises:
        ValueError: If the pool has too few isotherms, or a fold ends up below
            ``min_val_rows``.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    all_T = frame["temperature_C"].to_numpy(dtype=np.float64)
    counts = pd.Series(all_T).value_counts().sort_index()
    temperatures = counts.index.to_numpy(dtype=np.float64)
    if len(temperatures) < n_folds + 2:
        raise ValueError(
            f"Need at least {n_folds + 2} distinct isotherms for {n_folds} folds, "
            f"found {len(temperatures)}"
        )

    counts_array = counts.to_numpy(dtype=np.int64)
    pool_mask = np.ones(len(temperatures), dtype=bool)
    if keep_extreme_isotherms_in_train:
        pool_mask[0] = False
        pool_mask[-1] = False
    if pin_oversized_isotherms:
        even_share = len(all_T) / float(n_folds)
        oversized = counts_array > even_share
        if np.any(oversized & pool_mask):
            pinned = temperatures[oversized & pool_mask]
            logger.warning(
                "Pinning %d isotherm(s) to every fitting set because each holds "
                "more than an even fold's share (%.0f rows): %s. Holding one out "
                "would leave that fold training on materially less data than the "
                "others.",
                len(pinned), even_share,
                ", ".join(f"{t:g} C ({int(c)} rows)"
                          for t, c in zip(pinned, counts_array[oversized & pool_mask])),
            )
        pool_mask &= ~oversized
    pool_T = temperatures[pool_mask]
    pool_n = counts_array[pool_mask]
    if len(pool_T) < n_folds:
        raise ValueError(
            f"Only {len(pool_T)} isotherms remain assignable after pinning; "
            f"cannot build {n_folds} folds."
        )

    order = np.argsort(-pool_n, kind="stable")
    assigned: List[List[float]] = [[] for _ in range(n_folds)]
    loads = np.zeros(n_folds, dtype=np.int64)
    for position in order:
        temperature = float(pool_T[position])
        lightest = int(np.min(loads))
        candidates = [k for k in range(n_folds) if loads[k] == lightest]
        if len(candidates) > 1:
            # Prefer the fold whose existing isotherms sit furthest away, so a
            # fold does not end up as one contiguous temperature block.
            def separation(k: int) -> float:
                if not assigned[k]:
                    return float("inf")
                return float(min(abs(temperature - t) for t in assigned[k]))

            candidates.sort(key=separation, reverse=True)
        chosen = candidates[0]
        assigned[chosen].append(temperature)
        loads[chosen] += int(pool_n[position])

    folds: List[TemperatureFold] = []
    for fold_idx, held in enumerate(assigned):
        if not held:
            raise ValueError(f"Fold {fold_idx} received no isotherms; reduce n_folds")
        val_mask = np.isin(all_T, np.asarray(held, dtype=np.float64))
        n_val = int(np.sum(val_mask))
        if n_val < min_val_rows:
            raise ValueError(
                f"Fold {fold_idx} holds out only {n_val} rows (< {min_val_rows}); "
                "reduce n_folds."
            )
        folds.append(
            TemperatureFold(
                fold_idx=fold_idx,
                held_temperatures=np.sort(np.asarray(held, dtype=np.float64)),
                train_index=np.flatnonzero(~val_mask),
                val_index=np.flatnonzero(val_mask),
                scheme="grouped_balanced",
                regime="interpolation",
            )
        )
    return folds


def make_rolling_origin_folds(
    frame: pd.DataFrame,
    n_folds: int = 3,
    *,
    min_train_frac: float = 0.40,
    min_val_rows: int = 8,
) -> List[TemperatureFold]:
    """Folds that extrapolate in temperature, like the final protocol does.

    Read the ``regime='extrapolation'`` tag narrowly. Every fold here lives
    inside the training pool, which is entirely below ``split_temperature_C``,
    so this is *not* the same question the untouched high-temperature test set
    poses and it is no substitute for it. What the rolling origin buys is
    ordering: fold ``i`` fits on everything at or below a cut temperature and is
    scored on the next band above it, so checkpoint selection is at least
    ranking models by a short forward step rather than by an interpolation the
    model has been surrounded by. The decision about whether to keep a module is
    made on the test set, not here.

    Cut points are placed at quantiles of the **cumulative row count**, so the
    validation bands come out comparable in size without ever splitting an
    isotherm - which also removes the 17-row and 385-row folds the strided
    scheme produces.

    Args:
        frame: Training pool frame.
        n_folds: Number of rolling folds.
        min_train_frac: Row fraction reserved for the first fitting block.
        min_val_rows: Minimum rows a fold must hold out to be usable.

    Returns:
        List of :class:`TemperatureFold` with ``regime='extrapolation'``.

    Raises:
        ValueError: If the pool cannot support the requested number of folds.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if not 0.0 < min_train_frac < 1.0:
        raise ValueError(f"min_train_frac must lie in (0, 1), got {min_train_frac}")

    all_T = frame["temperature_C"].to_numpy(dtype=np.float64)
    isotherms = np.sort(np.unique(all_T))
    if len(isotherms) < n_folds + 1:
        raise ValueError(
            f"Need at least {n_folds + 1} distinct isotherms for {n_folds} rolling "
            f"folds, found {len(isotherms)}"
        )

    cumulative = np.array([float(np.mean(all_T <= t)) for t in isotherms])
    step = (1.0 - min_train_frac) / n_folds
    targets = [min_train_frac + i * step for i in range(n_folds + 1)]

    cut_positions: List[int] = []
    for target in targets:
        position = int(np.searchsorted(cumulative, target - 1e-12, side="left"))
        position = min(position, len(isotherms) - 1)
        if cut_positions and position <= cut_positions[-1]:
            position = cut_positions[-1] + 1
        cut_positions.append(position)
    cut_positions[-1] = max(cut_positions[-1], len(isotherms) - 1)
    if cut_positions[-1] > len(isotherms) - 1 or any(
        cut_positions[i] >= cut_positions[i + 1] for i in range(n_folds)
    ):
        raise ValueError(
            f"Cannot place {n_folds} rolling cuts over {len(isotherms)} isotherms "
            f"with min_train_frac={min_train_frac}; use fewer folds."
        )

    folds: List[TemperatureFold] = []
    for fold_idx in range(n_folds):
        low = float(isotherms[cut_positions[fold_idx]])
        high = float(isotherms[cut_positions[fold_idx + 1]])
        train_mask = all_T <= low
        val_mask = (all_T > low) & (all_T <= high)
        n_val = int(np.sum(val_mask))
        if n_val < min_val_rows:
            raise ValueError(
                f"Rolling fold {fold_idx} holds out only {n_val} rows "
                f"(< {min_val_rows}) over ({low}, {high}]; reduce n_folds."
            )
        folds.append(
            TemperatureFold(
                fold_idx=fold_idx,
                held_temperatures=np.unique(all_T[val_mask]),
                train_index=np.flatnonzero(train_mask),
                val_index=np.flatnonzero(val_mask),
                scheme="rolling_origin",
                regime="extrapolation",
            )
        )
    return folds


# 'regime' distinguishes how a fold is cut *within the training pool*. It never
# means "this fold is equivalent to the untouched test set": every fold, under
# every scheme, sits below split_temperature_C.
def make_random_group_folds(
    frame: pd.DataFrame,
    n_folds: int = 5,
    *,
    seed: int = 42,
    min_val_rows: int = 8,
) -> List[TemperatureFold]:
    """Standard random k-fold, grouped on the measurement condition.

    This is the ordinary random split: folds are drawn at random, every fold's
    fitting set spans the full temperature and composition range, and the
    validation set is an interpolation sample of the same population - which is
    what makes it a measure of how well the model learned.

    The one refinement over ``KFold`` is that the randomisation is over unique
    ``(T, w_input)`` conditions rather than over rows. These datasets are largely
    replicate measurements of the same condition from different sources: 85% of
    the ``MgCl2_MgSO4_H2O`` pool sits at a ``(T, x)`` that appears more than
    once. Splitting rows would put the *same condition* on both sides, so the
    validation score would partly measure recall of a value already seen rather
    than interpolation, and every arm's score would compress toward the top
    where they cannot be told apart. Grouping replicates is what
    ``sklearn.model_selection.GroupKFold`` exists for and is the standard
    treatment for repeated measurements.

    Conditions are shuffled and then assigned to whichever fold currently holds
    the fewest rows, so the folds come out balanced in rows despite replicate
    counts varying between conditions.

    Args:
        frame: Training pool frame.
        n_folds: Number of folds.
        seed: Shuffle seed.
        min_val_rows: Minimum rows a fold must hold out to be usable.

    Returns:
        List of :class:`TemperatureFold`.

    Raises:
        ValueError: If there are fewer distinct conditions than folds, or a
            fold falls below ``min_val_rows``.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    keys = frame[["temperature_C", "solute_1_wt_pct"]].to_numpy(dtype=np.float64)
    keys = np.round(keys, 9)
    _unique, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    n_groups = len(counts)
    if n_groups < n_folds:
        raise ValueError(
            f"Only {n_groups} distinct (T, w_input) conditions; cannot build "
            f"{n_folds} folds."
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_groups)
    assignment = np.empty(n_groups, dtype=np.int64)
    loads = np.zeros(n_folds, dtype=np.int64)
    for group in order:
        target = int(np.argmin(loads))
        assignment[group] = target
        loads[target] += int(counts[group])

    row_fold = assignment[inverse]
    all_T = frame["temperature_C"].to_numpy(dtype=np.float64)
    folds: List[TemperatureFold] = []
    for fold_idx in range(n_folds):
        val_mask = row_fold == fold_idx
        n_val = int(np.sum(val_mask))
        if n_val < min_val_rows:
            raise ValueError(
                f"Fold {fold_idx} holds out only {n_val} rows (< {min_val_rows}); "
                "reduce n_folds."
            )
        folds.append(
            TemperatureFold(
                fold_idx=fold_idx,
                held_temperatures=np.unique(all_T[val_mask]),
                train_index=np.flatnonzero(~val_mask),
                val_index=np.flatnonzero(val_mask),
                scheme="random_group",
                regime="interpolation",
            )
        )
    return folds


def make_random_row_folds(
    frame: pd.DataFrame,
    n_folds: int = 5,
    *,
    seed: int = 42,
    min_val_rows: int = 8,
) -> List[TemperatureFold]:
    """Plain row-level ``KFold``, with no grouping at all.

    Provided because it is the textbook default and because a run under it is
    the cleanest way to show what the grouping is worth. Be aware of what it
    does on this data: replicate measurements of one condition land on both
    sides of the split, so part of the validation score is recall rather than
    interpolation. ``audit_fold_leakage`` reports how many conditions are
    shared; on ``MgCl2_MgSO4_H2O`` it is roughly three quarters of the
    validation rows.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(frame))
    chunks = np.array_split(order, n_folds)
    all_T = frame["temperature_C"].to_numpy(dtype=np.float64)
    folds: List[TemperatureFold] = []
    for fold_idx, val_index in enumerate(chunks):
        val_mask = np.zeros(len(frame), dtype=bool)
        val_mask[val_index] = True
        if int(np.sum(val_mask)) < min_val_rows:
            raise ValueError(
                f"Fold {fold_idx} holds out only {int(np.sum(val_mask))} rows "
                f"(< {min_val_rows}); reduce n_folds."
            )
        folds.append(
            TemperatureFold(
                fold_idx=fold_idx,
                held_temperatures=np.unique(all_T[val_mask]),
                train_index=np.flatnonzero(~val_mask),
                val_index=np.flatnonzero(val_mask),
                scheme="random_rows",
                regime="interpolation",
            )
        )
    return folds


FOLD_SCHEMES: Tuple[str, ...] = (
    "random_group",
    "random_rows",
    "grouped_balanced",
    "grouped_strided",
    "rolling_origin",
)


def make_folds(
    frame: pd.DataFrame,
    n_folds: int,
    *,
    scheme: str = "random_group",
    min_train_frac: float = 0.40,
    min_val_rows: int = 8,
    seed: int = 42,
) -> List[TemperatureFold]:
    """Dispatch to the requested fold builder.

    ``'random_group'`` is the default: an ordinary random k-fold, grouped on the
    ``(T, w_input)`` condition so that replicate measurements of the same point
    do not straddle the split. The validation folds are interpolation samples of
    the training pool, which is what makes them a measure of fit quality, and
    every fold's fitting set spans the full range so the folds are comparable to
    each other and to the deployed model.

    The temperature-structured schemes remain available as labelled sensitivity
    runs. They are not defaults: none of them decides anything, because the
    retention criteria are measured on the untouched test set.

    Raises:
        ValueError: If ``scheme`` is unknown.
    """
    if scheme == "random_group":
        return make_random_group_folds(
            frame, n_folds=n_folds, seed=seed, min_val_rows=min_val_rows
        )
    if scheme == "random_rows":
        return make_random_row_folds(
            frame, n_folds=n_folds, seed=seed, min_val_rows=min_val_rows
        )
    if scheme == "rolling_origin":
        return make_rolling_origin_folds(
            frame,
            n_folds=n_folds,
            min_train_frac=min_train_frac,
            min_val_rows=min_val_rows,
        )
    if scheme == "grouped_balanced":
        return make_balanced_temperature_folds(
            frame, n_folds=n_folds, min_val_rows=min_val_rows
        )
    if scheme == "grouped_strided":
        return make_temperature_folds(
            frame, n_folds=n_folds, min_val_rows=min_val_rows
        )
    raise ValueError(f"Unknown fold scheme '{scheme}'. Known: {FOLD_SCHEMES}")


def audit_fold_leakage(
    frame: pd.DataFrame,
    folds: Sequence[TemperatureFold],
    *,
    decimals: int = 6,
) -> pd.DataFrame:
    """Report whether any ``(T, w_input)`` location appears on both sides.

    This is the check that rules out a plain row-level ``KFold``: 85% of the
    ``MgCl2_MgSO4_H2O`` pool is replicate measurements at an already-present
    ``(T, x)``, so a random split puts the *same location* in the fitting and
    the scoring set and the validation criterion loses its ability to separate
    the arms. Any grouped or rolling scheme must return zero shared locations.
    """
    locations = np.round(
        frame[["temperature_C", "solute_1_wt_pct"]].to_numpy(dtype=np.float64), decimals
    )
    keys = np.array([f"{row[0]}|{row[1]}" for row in locations])
    rows: List[Dict[str, object]] = []
    for fold in folds:
        train_keys = set(keys[fold.train_index])
        val_keys = set(keys[fold.val_index])
        shared = train_keys & val_keys
        rows.append(
            {
                "fold_idx": fold.fold_idx,
                "scheme": fold.scheme,
                "regime": fold.regime,
                "n_train": fold.n_train,
                "n_val": fold.n_val,
                "n_shared_locations": int(len(shared)),
                "shared_location_fraction": (
                    float(len(shared) / len(val_keys)) if val_keys else 0.0
                ),
            }
        )
    return pd.DataFrame(rows)


def describe_folds(folds: Sequence[TemperatureFold]) -> pd.DataFrame:
    """Return a tidy summary table of the fold layout."""
    return pd.DataFrame(
        [
            {
                "fold_idx": f.fold_idx,
                "scheme": f.scheme,
                "regime": f.regime,
                "n_held_isotherms": int(len(f.held_temperatures)),
                "held_T_min": float(np.min(f.held_temperatures)),
                "held_T_max": float(np.max(f.held_temperatures)),
                "n_train": f.n_train,
                "n_val": f.n_val,
                "val_row_share": (
                    float(f.n_val / (f.n_train + f.n_val)) if (f.n_train + f.n_val) else 0.0
                ),
            }
            for f in folds
        ]
    )
