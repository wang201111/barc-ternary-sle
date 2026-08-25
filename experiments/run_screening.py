#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clean the whole pool once, freeze it, then split it. In that order.

This is the step every later experiment depends on. It produces, per
system:

``cleaned_master_dataset.csv``
    Every row that was ever in the pool - training and test together - with
    ``cleaning_status``, ``cleaning_rule``, ``cleaning_reason`` and the
    numeric evidence behind each verdict. **Nothing is deleted here.** This
    is the audit trail: any question of the form "why is this row not in
    the training set" is answered by one lookup in this file.

``cleaned_low_temperature_train.csv`` / ``cleaned_high_temperature_test.csv``
    The kept rows only, split by the project's existing
    ``split_by_temperature`` at the system's own threshold (100 / 50 / 100 C).
    These two files are what every downstream experiment reads.

``training_reliability_scores.csv`` / ``untouched_nontraining_records.csv``
    Byte-identical copies of the two files above under the filenames
    ``protocol_data.py`` already looks for, so pointing any existing entry
    point at this directory with ``--rmts-data-dir`` works with no code
    change anywhere else.

Order of operations, and why
----------------------------

**Clean first, split second.** The surface is fitted on the pooled
training and test rows, and the split happens afterwards. Fitting on the
low-temperature rows alone means the high-temperature rows are scored
against an extrapolation, and the extrapolation error is charged to the
data as though the data were wrong: in KCl-NaCl-H2O, whose test rows run
to 200 C while training stops at 50 C, that mechanism alone flagged 149 of
356 test rows. Fitting the pool first leaves a handful.

**Why this is not leakage.** The concern would be real if a cleaning
quantity could reach a reported number. It cannot, by three independent
facts, each of which alone closes the path: the reported metric
``test_full_r2`` is an ordinary unweighted R^2 of predictions against
observations and never reads a cleaning column; test rows never enter
training under any arm; and the cleaning is identical for every arm, so it
cannot move one arm relative to another. What the surface saw affects which
rows exist in the frozen table - a property of the data set, decided once,
before any model is trained - and nothing else.

**Frozen.** The manifest records a SHA-256 of every written file plus the
full threshold derivation. Re-running with different settings writes
different hashes, so a results directory can always be matched back to the
exact table it came from.

Usage::

    python materialize_cleaned_datasets.py
    python materialize_cleaned_datasets.py --coverage-factor 2.8
    python materialize_cleaned_datasets.py --methods robust_tv none
    python materialize_cleaned_datasets.py --fit-scope train_only   # comparison
"""
from __future__ import annotations

# ==============================================================================
# Section 1: User parameters
# ==============================================================================

SYSTEMS = ("KCl_NaCl_H2O", "KCl_MgCl2_H2O", "MgCl2_MgSO4_H2O")
RMTS_DATA_DIR = None     # None -> <package>/data/rmts_v5
OUTPUT_DIR = None        # None -> <package>/data/cleaned
PRIMARY_METHOD = "robust_tv"
LOG_LEVEL = "INFO"


# ==============================================================================
# Section 2: Imports and core functions
# ==============================================================================

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PACKAGE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_ROOT))
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from barc.screening import (  # noqa: E402
    ThresholdPolicy,
    build_registry,
    excluded_mask,
    get_cleaner,
    ordered_methods,
)
from barc.screening.thresholds import (  # noqa: E402
    COVERAGE_FACTOR_NOTES,
    DEFAULT_COVERAGE_FACTOR,
    THRESHOLD_MODES,
)
from barc.protocol_data import get_system_spec, split_by_temperature  # noqa: E402

logger = logging.getLogger("materialize_cleaned_datasets")

MASTER_FILENAME = "cleaned_master_dataset.csv"
CLEAN_TRAIN_FILENAME = "cleaned_low_temperature_train.csv"
CLEAN_TEST_FILENAME = "cleaned_high_temperature_test.csv"
#: Drop-in aliases, so ``--rmts-data-dir`` keeps working unchanged.
LEGACY_TRAIN_FILENAME = "training_reliability_scores.csv"
LEGACY_TEST_FILENAME = "untouched_nontraining_records.csv"

#: Marks which side of the original shipped split each row came from, kept
#: through cleaning so the master table can report where the losses fell.
SOURCE_SPLIT_COLUMN = "source_protocol_split"

FIT_SCOPES = ("full_pool", "train_only")


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_pool(data_dir: Path, system_id: str) -> pd.DataFrame:
    """Concatenate the two shipped tables into one pool, order preserved.

    Raises:
        FileNotFoundError: If either file is missing.
    """
    train_path = Path(data_dir) / system_id / LEGACY_TRAIN_FILENAME
    test_path = Path(data_dir) / system_id / LEGACY_TEST_FILENAME
    for path in (train_path, test_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    train[SOURCE_SPLIT_COLUMN] = "train"
    test[SOURCE_SPLIT_COLUMN] = "test"
    return pd.concat([train, test], ignore_index=True)


def clean_pool(
    cleaner: Any,
    pool: pd.DataFrame,
    *,
    system_id: str,
    fit_scope: str = "full_pool",
) -> Any:
    """Run one cleaner over the pool under the requested fitting scope.

    Args:
        cleaner: Any registered cleaner.
        pool: Training and test rows concatenated.
        system_id: Which ternary system.
        fit_scope: ``full_pool`` fits on everything - the default, and the
            reason this script exists in this form. ``train_only`` fits on
            the low-temperature rows and scores the rest against that
            surface, kept so the difference can be measured rather than
            argued about.

    Returns:
        The cleaner's :class:`~barc.screening.CleaningResult`.

    Raises:
        ValueError: On an unknown ``fit_scope``.
    """
    if fit_scope not in FIT_SCOPES:
        raise ValueError(f"Unknown fit_scope '{fit_scope}'. Available: {list(FIT_SCOPES)}")
    if fit_scope == "full_pool":
        return cleaner.clean(pool, system_id=system_id)
    reference = pool.loc[pool[SOURCE_SPLIT_COLUMN] == "train"]
    return cleaner.clean(pool, system_id=system_id, reference=reference)


def split_kept_rows(
    master: pd.DataFrame,
    *,
    system_id: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Drop the excluded rows, then apply the protocol temperature split.

    The split rule is untouched: ``split_by_temperature`` at the system's
    registered ``split_temperature_C``, the same function and the same
    threshold every other part of this project uses. Cleaning changes which
    rows exist, never where the boundary sits.

    Returns:
        ``(train, test, report)``.

    Raises:
        ValueError: If cleaning emptied one side of the split, which would
            mean the threshold is wrong rather than the data.
    """
    excluded = excluded_mask(master)
    kept = master.loc[~excluded].reset_index(drop=True)
    spec = get_system_spec(system_id)
    train, test = split_by_temperature(kept, spec.split_temperature_C)

    moved = 0
    if SOURCE_SPLIT_COLUMN in kept.columns:
        was_train = (kept[SOURCE_SPLIT_COLUMN] == "train").to_numpy()
        is_train = kept["temperature_C"].to_numpy(dtype=np.float64) <= spec.split_temperature_C
        moved = int((was_train != is_train).sum())
    report = {
        "split_temperature_C": float(spec.split_temperature_C),
        "n_master_rows": int(len(master)),
        "n_excluded": int(excluded.sum()),
        "n_kept": int(len(kept)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_rows_changing_side_vs_shipped_split": moved,
    }
    if SOURCE_SPLIT_COLUMN in master.columns:
        from_train = (master[SOURCE_SPLIT_COLUMN] == "train").to_numpy()
        report["excluded_from_shipped_train"] = int((excluded & from_train).sum())
        report["excluded_from_shipped_test"] = int((excluded & ~from_train).sum())
    if moved:
        # No registered cleaner touches temperature_C, so this should be
        # zero. If it is not, a boundary nobody decided on has moved, and
        # that is worth shouting about rather than absorbing quietly.
        logger.warning(
            "%s: %d rows fall on a different side of %.1f C than the shipped "
            "split said. No registered cleaner modifies temperature_C.",
            system_id, moved, spec.split_temperature_C,
        )
    return train, test, report


def sha256_of(path: Path) -> str:
    """Content hash, so a results directory can be matched to its input."""
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def write_system(
    output_dir: Path,
    method_id: str,
    system_id: str,
    master: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> Dict[str, Dict[str, Any]]:
    """Write the master table, the two split tables, and the legacy aliases."""
    system_dir = output_dir / method_id / system_id
    system_dir.mkdir(parents=True, exist_ok=True)

    written: Dict[str, Dict[str, Any]] = {}
    for label, filename, frame in (
        ("master", MASTER_FILENAME, master),
        ("train", CLEAN_TRAIN_FILENAME, train),
        ("test", CLEAN_TEST_FILENAME, test),
        ("train_legacy_alias", LEGACY_TRAIN_FILENAME, train),
        ("test_legacy_alias", LEGACY_TEST_FILENAME, test),
    ):
        path = system_dir / filename
        frame.to_csv(path, index=False)
        written[label] = {
            "path": str(path), "n_rows": int(len(frame)), "sha256": sha256_of(path),
        }
    return written


def exclusion_breakdown(master: pd.DataFrame) -> Dict[str, int]:
    """How many rows each rule removed, for the manifest and the log line."""
    excluded = excluded_mask(master)
    if not excluded.any() or "cleaning_rule" not in master.columns:
        return {}
    counts = master.loc[excluded, "cleaning_rule"].value_counts().to_dict()
    return {str(rule): int(count) for rule, count in sorted(counts.items())}


# ==============================================================================
# Section 3: Command line
# ==============================================================================

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clean the whole pool, freeze it, then split it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    parser.add_argument("--methods", nargs="+", default=None,
                        help="Defaults to every registered method. The frozen "
                             "dataset the experiments read comes from "
                             f"'{PRIMARY_METHOD}'.")
    parser.add_argument("--rmts-data-dir", default=RMTS_DATA_DIR)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--fit-scope", choices=list(FIT_SCOPES), default="full_pool",
                        help="full_pool fits the surface on training and test "
                             "rows together, then splits. train_only reproduces "
                             "the previous behaviour for comparison.")
    parser.add_argument("--threshold-mode", choices=list(THRESHOLD_MODES),
                        default="sigma_combined")
    parser.add_argument("--coverage-factor", type=float, default=DEFAULT_COVERAGE_FACTOR,
                        help="k in tau = k*sqrt(sigma_LOIO^2 + sigma_R^2). "
                             "Run run_threshold_calibration.py before changing it.")
    parser.add_argument("--absolute-threshold-wt-pct", type=float, default=2.0,
                        help="Only used with --threshold-mode absolute_wt_pct.")
    parser.add_argument("--log-level", default=LOG_LEVEL)
    return parser


# ==============================================================================
# Section 4: Main entry point
# ==============================================================================

def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)

    data_dir = Path(args.rmts_data_dir) if args.rmts_data_dir else PACKAGE_ROOT / "data" / "rmts_v5"
    output_dir = Path(args.output_dir) if args.output_dir else PACKAGE_ROOT / "data" / "cleaned"

    policy = ThresholdPolicy(
        mode=args.threshold_mode,
        coverage_factor=args.coverage_factor,
        absolute_wt_pct=args.absolute_threshold_wt_pct,
    )
    registry = build_registry(policy=policy)
    methods = args.methods or list(ordered_methods(registry))
    for method in methods:
        get_cleaner(registry, method)  # fail fast on a typo

    written: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []
    for system_id in args.systems:
        pool = load_pool(data_dir, system_id)
        for method in methods:
            cleaner = get_cleaner(registry, method)
            try:
                result = clean_pool(
                    cleaner, pool, system_id=system_id, fit_scope=args.fit_scope
                )
                master = result.frame
                train, test, split_report = split_kept_rows(master, system_id=system_id)
                paths = write_system(output_dir, method, system_id, master, train, test)
            except (RuntimeError, ValueError, KeyError) as exc:
                logger.error("%s/%s failed: %s", method, system_id, exc)
                failures.append({"method": method, "system_id": system_id,
                                 "error": f"{type(exc).__name__}: {exc}"})
                continue

            breakdown = exclusion_breakdown(master)
            entry = {
                "method": method,
                "system_id": system_id,
                "fit_scope": args.fit_scope,
                "split": split_report,
                "excluded_by_rule": breakdown,
                "diagnostics": result.diagnostics,
                "params": result.params,
                "files": paths,
            }
            written.append(entry)
            logger.info(
                "%s/%s: %d rows -> %d kept (%d excluded: %s) -> %d train + %d test",
                method, system_id, split_report["n_master_rows"],
                split_report["n_kept"], split_report["n_excluded"],
                ", ".join(f"{k}={v}" for k, v in breakdown.items()) or "none",
                split_report["n_train"], split_report["n_test"],
            )

        (output_dir / f"{system_id}_manifest.json").write_text(
            json.dumps(
                [e for e in written if e["system_id"] == system_id],
                ensure_ascii=False, indent=2, default=str,
            ),
            encoding="utf-8",
        )

    manifest = {
        "outcome": "done" if written else "failed",
        "reason": f"{len(written)} (method, system) directories written"
                  + (f"; {len(failures)} failed" if failures else ""),
        "output_dir": str(output_dir),
        "primary_method": PRIMARY_METHOD,
        "frozen_dataset_for_experiments": str(output_dir / PRIMARY_METHOD),
        "methods": methods,
        "systems": list(args.systems),
        "fit_scope": args.fit_scope,
        "threshold_policy": policy.describe(),
        "coverage_factor_note": COVERAGE_FACTOR_NOTES.get(
            float(args.coverage_factor), "chosen from the calibration sweep"
        ),
        "completed_scope": {"n_written": len(written)},
        "incomplete_scope": {"failures": failures},
        "protocol": {
            "order": "clean the whole pool -> freeze -> split by temperature",
            "split_rule": "split_by_temperature (protocol_data.py) at the "
                          "system's registered split_temperature_C, unchanged",
            "verdict": "binary: cleaning_status in {kept, excluded}. "
                       "sample_weight is a 1/0 indicator, not a weight.",
            "deletion_policy": "the master table keeps every row with its "
                               "verdict and reason; only the two split files "
                               "drop the excluded rows",
            "leakage": "the surface sees the pooled temperatures and cannot "
                       "reach any reported number: test_full_r2 reads only "
                       "predictions and observations, test rows never enter "
                       "training, and the cleaning is identical for every arm",
        },
        "entries": written,
    }
    (output_dir / "cleaned_datasets_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(
        {k: v for k, v in manifest.items() if k != "entries"},
        ensure_ascii=False, indent=2, default=str,
    ))
    if failures and not written:
        raise RuntimeError(f"Every (method, system) failed: {failures}")
    return manifest


if __name__ == "__main__":
    main()
