# -*- coding: utf-8 -*-
"""Metrics for the four evidence groups the ablation has to report.

* **Downstream value** - R-squared, RMSE, MAE on the untouched high-temperature
  test set, in three nested views (full / boundary-supported window / interior).
* **Training-domain coverage** - what the augmentation actually did to the gaps.
* **Physical plausibility of synthetic points** - monotonicity violations,
  largest reverse increase, out-of-domain fraction, standardised deviation from
  the RMTS trend surface, deviation in the binary-boundary neighbourhood.
* **Synthetic influence** - how much of the training signal the synthetic points
  carry, so a "gain" produced by drowning the real data in pseudo-labels is
  visible rather than hidden.

A scatter plot of red and blue points showing that two clouds overlap is not
evidence for any of these, which is why none of it is a figure-only claim.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

from barc import bootstrap  # noqa: F401  installs the vendor path
import pandas as pd

logger = logging.getLogger(__name__)


# ==============================================================================
# Downstream regression metrics
# ==============================================================================

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str = "") -> Dict[str, float]:
    """Return R-squared, RMSE, MAE and the worst absolute error.

    Raises:
        ValueError: If the arrays disagree in length or are empty.
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: WPS433

    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")
    if len(y_true) == 0:
        raise ValueError("Cannot score an empty evaluation set")
    if not np.all(np.isfinite(y_pred)):
        raise ValueError("Predictions contain non-finite values")

    return {
        f"{prefix}r2": float(r2_score(y_true, y_pred)),
        f"{prefix}rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        f"{prefix}mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}max_abs_error": float(np.max(np.abs(y_true - y_pred))),
        f"{prefix}n": float(len(y_true)),
    }


# ==============================================================================
# Training-domain coverage
# ==============================================================================

def _pairwise_min_distance(query: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    if len(anchors) == 0:
        return np.full(len(query), np.inf)
    diff = query[:, None, :] - anchors[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2)).min(axis=1)


def coverage_metrics(
    X_real: np.ndarray,
    X_synthetic: np.ndarray,
    domain: Any,
    *,
    probe_grid: int = 100,
) -> Dict[str, float]:
    """Quantify how the synthetic points changed training-domain coverage.

    Coverage is measured on a probe lattice over the unit-normalised training
    box: for each probe point, the distance to the nearest supervision point.
    The worst such distance is the largest region the model has to interpolate
    across with no supervision at all.

    Args:
        X_real: Real fitting rows ``[n, 2]``.
        X_synthetic: Synthetic rows ``[m, 2]``; may be empty.
        domain: A a training-domain descriptor.
        probe_grid: Probe lattice resolution per axis.

    Returns:
        Dictionary of coverage statistics, before and after augmentation.
    """
    real_n = domain.normalise(X_real)
    T_axis = np.linspace(domain.T_min, domain.T_max, probe_grid)
    u_axis = np.linspace(0.0, 1.0, probe_grid)
    T_mesh, u_mesh = np.meshgrid(T_axis, u_axis, indexing="ij")
    ceiling = domain.x_upper(T_mesh.ravel())
    probes = np.column_stack(
        [T_mesh.ravel(), domain.x_min + u_mesh.ravel() * np.maximum(ceiling - domain.x_min, 0.0)]
    )
    probes_n = domain.normalise(probes)

    before = _pairwise_min_distance(probes_n, real_n)
    metrics = {
        "coverage_max_gap_before": float(before.max()),
        "coverage_mean_gap_before": float(before.mean()),
    }

    if X_synthetic is None or len(X_synthetic) == 0:
        metrics.update(
            {
                "coverage_max_gap_after": metrics["coverage_max_gap_before"],
                "coverage_mean_gap_after": metrics["coverage_mean_gap_before"],
                "coverage_max_gap_reduction": 0.0,
            }
        )
        return metrics

    combined = np.vstack([real_n, domain.normalise(X_synthetic)])
    after = _pairwise_min_distance(probes_n, combined)
    metrics.update(
        {
            "coverage_max_gap_after": float(after.max()),
            "coverage_mean_gap_after": float(after.mean()),
            "coverage_max_gap_reduction": float(before.max() - after.max()),
        }
    )
    return metrics


def isotherm_gap_metrics(X: np.ndarray) -> Dict[str, float]:
    """Largest gaps along each axis, in physical units."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
    temperatures = np.unique(X[:, 0])
    temperature_gap = float(np.max(np.diff(temperatures))) if len(temperatures) > 1 else 0.0

    composition_gaps = []
    for value in temperatures:
        compositions = np.unique(X[X[:, 0] == value, 1])
        if len(compositions) > 1:
            composition_gaps.append(float(np.max(np.diff(compositions))))
    return {
        "max_temperature_gap_C": temperature_gap,
        "max_isotherm_composition_gap_wt_pct": (
            float(np.max(composition_gaps)) if composition_gaps else 0.0
        ),
    }


# ==============================================================================
# Physical plausibility of synthetic points
# ==============================================================================

def synthetic_physics_metrics(
    X_synthetic: np.ndarray,
    y_synthetic: np.ndarray,
    *,
    domain: Any,
    rmts_predict_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    sigma_exp_wt_pct: Optional[float] = None,
    input_teacher: Optional[Any] = None,
    output_teacher: Optional[Any] = None,
    boundary_neighbourhood_wt_pct: float = 2.0,
    monotonicity_tolerance: float = 1e-9,
) -> Dict[str, float]:
    """Audit the synthetic points against the physics they must not violate.

    Args:
        X_synthetic: Synthetic rows ``[m, 2]``.
        y_synthetic: Synthetic labels ``[m]``.
        domain: The training domain used for the out-of-domain check.
        rmts_predict_fn: Optional trend-surface predictor for the standardised
            deviation check.
        sigma_exp_wt_pct: Observation scale used to standardise that deviation.
        input_teacher: Optional binary teacher ``f(T) -> w_input`` saturation.
        output_teacher: Optional binary teacher ``f(T) -> w_output`` saturation.
        boundary_neighbourhood_wt_pct: Width of the boundary strip in which the
            deviation from the binary curve is reported.
        monotonicity_tolerance: Tolerance for the non-increasing check.

    Returns:
        Dictionary of audit statistics. Returns zeros with ``n_synthetic=0``
        when there are no synthetic points.
    """
    X_synthetic = np.asarray(X_synthetic, dtype=np.float64).reshape(-1, 2)
    y_synthetic = np.asarray(y_synthetic, dtype=np.float64).ravel()
    metrics: Dict[str, float] = {"n_synthetic": float(len(X_synthetic))}
    if len(X_synthetic) == 0:
        return metrics

    # --- monotonicity along composition, per isotherm ---
    violations = 0
    max_increase = 0.0
    frame = pd.DataFrame({"T": X_synthetic[:, 0], "x": X_synthetic[:, 1], "y": y_synthetic})
    for _value, group in frame.groupby("T"):
        ordered = group.sort_values("x")
        if len(ordered) < 2:
            continue
        difference = np.diff(ordered["y"].to_numpy(dtype=np.float64))
        violations += int(np.sum(difference > monotonicity_tolerance))
        max_increase = max(max_increase, float(np.max(np.maximum(difference, 0.0))))
    metrics["synthetic_monotonicity_violations"] = float(violations)
    metrics["synthetic_max_reverse_increase_wt_pct"] = max_increase

    # --- domain containment ---
    ceiling = domain.x_upper(X_synthetic[:, 0])
    outside = (
        (X_synthetic[:, 0] < domain.T_min)
        | (X_synthetic[:, 0] > domain.T_max)
        | (X_synthetic[:, 1] < domain.x_min - 1e-9)
        | (X_synthetic[:, 1] > ceiling + 1e-9)
    )
    metrics["synthetic_out_of_domain_fraction"] = float(np.mean(outside))
    metrics["synthetic_negative_label_fraction"] = float(np.mean(y_synthetic < 0.0))

    # --- deviation from the trend surface ---
    if rmts_predict_fn is not None:
        trend = np.asarray(rmts_predict_fn(X_synthetic), dtype=np.float64).ravel()
        residual = y_synthetic - trend
        metrics["synthetic_rmts_mae_wt_pct"] = float(np.mean(np.abs(residual)))
        if sigma_exp_wt_pct and sigma_exp_wt_pct > 0:
            standardised = residual / float(sigma_exp_wt_pct)
            metrics["synthetic_rmts_abs_z_mean"] = float(np.mean(np.abs(standardised)))
            metrics["synthetic_rmts_abs_z_p95"] = float(
                np.percentile(np.abs(standardised), 95)
            )

    # --- behaviour near the binary boundaries ---
    if output_teacher is not None:
        near_left = X_synthetic[:, 1] <= boundary_neighbourhood_wt_pct
        if np.any(near_left):
            target = output_teacher(X_synthetic[near_left, 0].reshape(-1, 1)).ravel()
            metrics["synthetic_left_boundary_mae_wt_pct"] = float(
                np.mean(np.abs(y_synthetic[near_left] - target))
            )
            metrics["synthetic_left_boundary_n"] = float(np.sum(near_left))
    if input_teacher is not None:
        saturation = input_teacher(X_synthetic[:, 0].reshape(-1, 1)).ravel()
        near_right = (saturation - X_synthetic[:, 1]) <= boundary_neighbourhood_wt_pct
        if np.any(near_right):
            # Approaching input saturation, the output component must vanish.
            metrics["synthetic_right_boundary_mae_wt_pct"] = float(
                np.mean(np.abs(y_synthetic[near_right]))
            )
            metrics["synthetic_right_boundary_n"] = float(np.sum(near_right))

    return metrics


# ==============================================================================
# Physical consistency of the fitted predictor
# ==============================================================================

def physics_consistency_metrics(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    *,
    input_teacher: Any,
    output_teacher: Any,
    T_min: float,
    T_max: float,
    w_max: float,
    grid_resolution: int = 100,
) -> Dict[str, float]:
    """Boundary consistency and thermodynamic smoothness of a fitted predictor.

    Delegates to the vendored :class:`PhysicalConsistencyEvaluator` so that the
    numbers stay comparable with the published ones, but evaluates on the
    boundary-supported temperature window instead of the hard-coded default
    range: scoring boundary consistency at temperatures where the binary teacher
    itself is extrapolating measures the teacher, not the model.

    Args:
        predict_fn: Maps physical ``[T, w_input]`` rows to ``w_output``.
        input_teacher: Binary teacher for the input solute.
        output_teacher: Binary teacher for the output solute.
        T_min / T_max: Evaluation window.
        w_max: Upper composition bound for the smoothness grid.
        grid_resolution: Grid resolution per axis.

    Returns:
        Dictionary of physics scores.
    """
    from utils_solubility import PhysicalConsistencyEvaluator, PhysicsConfig  # noqa: WPS433

    config = PhysicsConfig(
        T_min=float(T_min),
        T_max=float(T_max),
        W_min=0.0,
        W_max=float(w_max),
        T_boundary_points=int(grid_resolution),
    )
    evaluator = PhysicalConsistencyEvaluator(
        input_boundary_model=input_teacher,
        output_boundary_model=output_teacher,
        config=config,
    )

    T_axis = np.linspace(T_min, T_max, grid_resolution)
    w_axis = np.linspace(0.0, w_max, grid_resolution)
    T_mesh, w_mesh = np.meshgrid(T_axis, w_axis)
    grid = np.column_stack([T_mesh.ravel(), w_mesh.ravel()])
    predictions = np.asarray(predict_fn(grid), dtype=np.float64).ravel()
    predicted_data = np.column_stack([grid[:, 0], grid[:, 1], predictions])

    score, results = evaluator.evaluate_with_predictor(predict_fn, predicted_data)
    return {
        "physics_overall_score": float(score),
        "physics_boundary_score": float(results["boundary_score"]),
        "physics_smoothness_score": float(results["smoothness_score"]),
        "physics_boundary_error": float(results["boundary_error"]),
        "physics_smoothness_eta": float(results["smoothness_eta"]),
        "physics_input_boundary_nrmse": float(
            results["boundary_details"]["input_nrmse"]
        ),
        "physics_output_boundary_nrmse": float(
            results["boundary_details"]["output_nrmse"]
        ),
    }


# ==============================================================================
# Aggregation across folds and seeds
# ==============================================================================

def aggregate_records(
    records: Sequence[Dict[str, Any]],
    group_keys: Sequence[str],
    metric_keys: Sequence[str],
) -> pd.DataFrame:
    """Mean, standard deviation and count of each metric within each group."""
    if not records:
        raise ValueError("No records to aggregate")
    frame = pd.DataFrame(list(records))
    missing = [key for key in group_keys if key not in frame.columns]
    if missing:
        raise ValueError(f"Grouping keys absent from the records: {missing}")

    present = [key for key in metric_keys if key in frame.columns]
    if not present:
        raise ValueError("None of the requested metrics are present in the records")

    grouped = frame.groupby(list(group_keys), dropna=False)[present]
    summary = grouped.agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{statistic}" for metric, statistic in summary.columns]
    return summary.reset_index()
