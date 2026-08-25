# -*- coding: utf-8 -*-
"""RTV: a robust total-variation surface fitted from ternary data alone.

.. math:: F(T, x) = \\mathrm{tensor\\text{-}spline}(T, x)

fitted by iteratively reweighted least squares with a Huber data term
(down-weights outliers continuously during the fit) and a total-variation
penalty on second differences (an L1-like penalty, which permits genuine
slope changes and kinks instead of smoothing them away - ternary isotherms
really do have kinks near invariant points). One hyper-parameter, ``lambda``,
is selected per system by leave-one-isotherm-out validation, taking the
smoothest value within a tolerance of the best score.

**No binary data enters this at all.** An earlier version of this class -
BCR-HTV - decomposed the surface as ``L_binary(T,x) + phi(T,x)*G(T,x)``,
using an independently measured binary saturation curve ``b(T)`` as an
additive baseline and a fixed blending function ``phi(u) = 4u(1-u)`` (with
``u = x/a(T)``) that forced the surface to equal ``b(T)`` exactly at the
edge and blended toward the fitted ``G`` moving inward. That construction
was removed, and it is worth being precise about why, because the reason is
a mechanism problem rather than a tuning problem.

``phi`` depends on composition only, never on temperature - it asserts,
architecturally, that "how fast the ternary surface departs from the binary
edge" is the same fixed shape at every temperature. That is not a physical
law, and it was measurably false: at a fixed composition near
MgCl2_MgSO4_H2O's output-salt edge, the gap between the observed value and
the binary curve grows from +3.4 wt% at 103 C to -17.2 wt% at 183 C
(salting-out accelerates with temperature). Because the shared ``G`` also
had to stay smooth across the whole temperature range with only a handful
of basis functions, it could not represent that acceleration, and the
mismatch between an assumption that does not depend on T and a reality that
does landed on the residual - which the cleaning step then read as "the data
is wrong," when the data was a smooth, internally consistent, physically
expected trend that the architecture simply could not express. Rows in
that region were being excluded for disagreeing with a shape nobody
independently measured, not for disagreeing with other data.

There is also a second, structural reason this does not belong in a
*cleaning* surface specifically, independent of whether it works: at least
one of the modules this project ablates downstream (LDPC, via
``ldpc_solubility.ConformingCorrectedModel``) anchors its own predictions to
these same binary edges with the same kind of temperature-invariant decay
assumption. A cleaner that shares that assumption does not treat the
cleaning step as neutral with respect to the question the ablation is
asking - it would tend to remove exactly the ternary evidence that could
show boundary-anchoring failing, before the arm that anchors ever gets
evaluated against it. Freezing the cleaning step for every arm (see
:mod:`barc.screening.base`) closes the *inter-arm* fairness question;
it does nothing about a cleaner that imports one arm's physical assumption
into the definition of "clean" for everyone. The only way to close that one
is for the cleaner not to hold that assumption at all.

**Does removing it lose anything a cleaning step needs?** Checked, not
assumed: with the binary decomposition gone, the surface still separates
MgCl2_MgSO4_H2O's four independently-known-bad rows (``::9370``, ``::9411``,
``::9369``, ``::9410``, contradicted by the binary curve at essentially
``x=0``) from the two known-good rows at the same condition (``::23932``,
``::23941``) - residuals 5.7-6.5 wt% against a 2.48 wt% threshold for the
bad rows, -0.23 wt% for the good ones. What does the separating is the
*other* ternary rows at that condition, not an imported binary value: there
is enough real measurement density near this edge for the surface to be
locally accurate on ternary evidence alone. Where that density genuinely
is not there, the surface has no basis to judge a row either way, and
"insufficient evidence" is the honest answer - not a borrowed one.

**Inputs.** ``temperature_C``, ``solute_1_wt_pct``, ``solute_2_wt_pct``, and
nothing else. ``solid_phase_standardized`` is never read, not to group rows,
not to protect them, not to convict them - ``test_rtv_never_uses_phase_labels``
checks this by shuffling and blanking the column and asserting the output
cannot tell the difference. No binary saturation file is read, and no
column derived from one is produced.

**The verdict is binary and the threshold is absolute.** Each row's distance
from the fitted surface is compared against

.. math:: \\tau = k \\sqrt{\\sigma_{\\mathrm{LOIO}}^2 + \\sigma_R^2}

and the row is kept or excluded, with no intermediate state. See
:mod:`barc.screening.thresholds` for the derivation of both sigmas and
why a quantile scale could not be defended.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .base import (
    CleaningResult,
    attach_status,
    hard_invalid_mask,
    huber_weights,
    robust_sigma,
    validate_frame,
)
from .thresholds import (
    MAD_TO_SIGMA,
    ThresholdPolicy,
    count_condition_conflicts,
    estimate_reproducibility_sigma,
)

logger = logging.getLogger(__name__)

# Fixed for the whole project - only lambda is selected per system, so "how
# many knobs were turned" has a short and checkable answer. These are upper
# bounds; choose_basis() scales them down for a system too small to support
# the full basis (see its docstring for why an over-parameterised branch is
# a silent failure mode, not a safe default).
N_BASIS_T = 8
N_BASIS_X = 10
SPLINE_DEGREE = 3
HUBER_DELTA = 1.5
SMOOTH_EPS = 1e-3
MAX_ITER_CV = 12
MAX_ITER_FINAL = 30
RIDGE = 1e-7
DAMPING = 0.5
LAMBDA_GRID: Tuple[float, ...] = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
SELECTION_TOLERANCE = 0.10
MIN_ROWS_PER_FOLD = 6
MIN_FOLDS = 3
MAX_FOLDS = 8
ISOTHERM_ROUNDING_C = 0.5


# ==============================================================================
# Design matrices
# ==============================================================================

def bspline_basis(x: np.ndarray, n_basis: int, degree: int = SPLINE_DEGREE) -> np.ndarray:
    """Clamped B-spline design matrix on ``[0, 1]``.

    Inputs are clipped rather than extrapolated: the caller has already
    normalised into ``[0, 1]``, and silently extrapolating a spline basis is
    how a saturation curve ends up with a physically impossible value far
    from any data.

    Raises:
        ValueError: If ``n_basis`` is too small for the requested degree.
    """
    from scipy.interpolate import BSpline  # noqa: WPS433 - heavy import

    if n_basis < degree + 1:
        raise ValueError(f"n_basis={n_basis} is too small for degree={degree}")
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    n_internal = n_basis - degree - 1
    internal = (
        np.linspace(0.0, 1.0, n_internal + 2)[1:-1] if n_internal > 0 else np.array([])
    )
    knots = np.r_[np.zeros(degree + 1), internal, np.ones(degree + 1)]
    return BSpline.design_matrix(x, knots, degree, extrapolate=True).toarray()


def _difference_matrix(n: int, order: int) -> np.ndarray:
    return np.diff(np.eye(n), n=order, axis=0)


def make_design(
    t_norm: np.ndarray,
    x_norm: np.ndarray,
    *,
    n_t: int = N_BASIS_T,
    n_x: int = N_BASIS_X,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tensor-product basis and the stacked second-difference operator.

    The penalty stacks curvature in temperature, curvature in composition,
    and the mixed term, so smoothing is applied to the surface rather than
    to each isotherm independently - that cross-temperature sharing is what
    lets a sparse isotherm borrow strength from its neighbours.

    Returns:
        ``(B, D)`` with ``B`` of shape ``[N, n_t*n_x]``.
    """
    b_t = bspline_basis(t_norm, n_t)
    b_x = bspline_basis(x_norm, n_x)
    design = np.einsum("ij,ik->ijk", b_t, b_x).reshape(len(b_t), n_t * n_x)
    d_tt = np.kron(_difference_matrix(n_t, 2), np.eye(n_x))
    d_xx = np.kron(np.eye(n_t), _difference_matrix(n_x, 2))
    d_tx = np.sqrt(2.0) * np.kron(_difference_matrix(n_t, 1), _difference_matrix(n_x, 1))
    return design, np.vstack([d_tt, d_xx, d_tx])


def choose_basis(n_rows: int, n_isotherms: int) -> Tuple[int, int]:
    """Basis sizes a system of this size can actually support.

    An 8x10 tensor basis is 80 coefficients. Imposed on a small system it
    interpolates, in-sample residuals collapse toward zero, and a scale
    derived from them convicts nothing - the failure is silent, which is the
    dangerous kind. Sizes are capped by the data: never more temperature
    basis functions than there are distinct isotherms, and roughly one
    coefficient per four rows.
    """
    n_t = int(np.clip(min(n_isotherms, N_BASIS_T), SPLINE_DEGREE + 1, N_BASIS_T))
    budget = max(n_rows // 4, SPLINE_DEGREE + 1)
    n_x = int(np.clip(budget // max(n_t, 1), SPLINE_DEGREE + 1, N_BASIS_X))
    return n_t, n_x


# ==============================================================================
# Robust fit
# ==============================================================================

def _fit_once(
    T: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    lam: float,
    *,
    t_min: float,
    t_max: float,
    x_min: float,
    x_max: float,
    y_scale: float,
    max_iter: int,
    n_t: int = N_BASIS_T,
    n_x: int = N_BASIS_X,
) -> Dict[str, Any]:
    """One IRLS fit of the surface at a fixed ``lambda``.

    Both axes are normalised by the *data's own* range - never by anything
    derived from a binary curve - so the fit depends only on what was
    actually measured.
    """
    t_norm = (T - t_min) / max(t_max - t_min, 1e-9)
    x_norm = (x - x_min) / max(x_max - x_min, 1e-9)
    design, penalty = make_design(t_norm, x_norm, n_t=n_t, n_x=n_x)

    target = y / y_scale
    n_rows, n_params = design.shape
    n_penalty = penalty.shape[0]

    beta = np.linalg.lstsq(design, target, rcond=1e-6)[0]
    data_w = np.ones(n_rows)
    curv_w = np.ones(n_penalty)
    history: List[Dict[str, float]] = []

    for iteration in range(max_iter):
        lhs = (design.T @ (design * data_w[:, None])) / max(n_rows, 1)
        lhs += lam * (penalty.T @ (penalty * curv_w[:, None])) / max(n_penalty, 1)
        lhs += RIDGE * np.eye(n_params)
        rhs = (design.T @ (data_w * target)) / max(n_rows, 1)
        try:
            beta_new = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            beta_new = np.linalg.lstsq(lhs, rhs, rcond=1e-10)[0]

        residual = target - design @ beta_new
        sigma = robust_sigma(residual, floor=5e-3)
        data_w_new = huber_weights(residual, sigma, HUBER_DELTA)
        curvature = penalty @ beta_new
        curv_w_new = 1.0 / np.sqrt(curvature * curvature + SMOOTH_EPS**2)

        change = float(np.max(np.abs(beta_new - beta)))
        history.append({"iteration": iteration + 1, "max_change": change})

        beta = DAMPING * beta + (1.0 - DAMPING) * beta_new
        data_w = DAMPING * data_w + (1.0 - DAMPING) * data_w_new
        curv_w = DAMPING * curv_w + (1.0 - DAMPING) * curv_w_new
        if change < 2e-4 and iteration >= 5:
            break

    return {
        "beta": beta, "t_min": t_min, "t_max": t_max, "x_min": x_min, "x_max": x_max,
        "y_scale": y_scale, "lambda": float(lam), "n_t": n_t, "n_x": n_x,
        "history": history, "roughness": float(np.mean(np.abs(penalty @ beta))),
    }


def predict(model: Dict[str, Any], T: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Evaluate the fitted surface and clip to the physical simplex."""
    T = np.asarray(T, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    t_norm = (T - model["t_min"]) / max(model["t_max"] - model["t_min"], 1e-9)
    x_norm = (x - model["x_min"]) / max(model["x_max"] - model["x_min"], 1e-9)
    design, _ = make_design(t_norm, x_norm, n_t=model["n_t"], n_x=model["n_x"])
    prediction = (design @ model["beta"]) * model["y_scale"]
    return np.clip(prediction, 0.0, np.maximum(100.0 - x, 0.0))


# ==============================================================================
# Leave-one-isotherm-out selection
# ==============================================================================

def _select_folds(isotherms: pd.Series) -> List[float]:
    """Pick which whole isotherms to hold out.

    Whole isotherms, not random rows: rows within one isotherm come from the
    same table and are not independent, so holding out random rows would let
    a neighbour in the same table leak the answer and make every lambda look
    equally good.
    """
    counts = isotherms.value_counts().sort_index()
    eligible = counts[counts >= MIN_ROWS_PER_FOLD]
    if len(eligible) < MIN_FOLDS:
        return []
    temps = [float(t) for t in eligible.index]
    if len(temps) <= MAX_FOLDS:
        return sorted(temps)
    picks = np.unique(np.round(np.linspace(0, len(temps) - 1, MAX_FOLDS)).astype(int))
    return sorted(float(temps[i]) for i in picks)


def _loio_error(
    frame: pd.DataFrame,
    lam: float,
    folds: Sequence[float],
    *,
    y_scale: float,
    n_t: int,
    n_x: int,
) -> float:
    """Median absolute held-out error across the fold isotherms."""
    errors: List[float] = []
    for fold_t in folds:
        held_out = frame["_isotherm"] == fold_t
        train, test = frame[~held_out], frame[held_out]
        if len(train) < 10 or test.empty:
            continue
        T_tr = train["temperature_C"].to_numpy(dtype=np.float64)
        x_tr = train["solute_1_wt_pct"].to_numpy(dtype=np.float64)
        model = _fit_once(
            T_tr, x_tr, train["solute_2_wt_pct"].to_numpy(dtype=np.float64), lam,
            t_min=float(T_tr.min()), t_max=float(T_tr.max()),
            x_min=float(x_tr.min()), x_max=float(x_tr.max()),
            y_scale=y_scale, max_iter=MAX_ITER_CV, n_t=n_t, n_x=n_x,
        )
        predicted = predict(
            model, test["temperature_C"].to_numpy(dtype=np.float64),
            test["solute_1_wt_pct"].to_numpy(dtype=np.float64),
        )
        observed = test["solute_2_wt_pct"].to_numpy(dtype=np.float64)
        errors.extend(np.abs(observed - predicted).tolist())
    return float(np.median(errors)) if errors else float("nan")


def select_lambda(
    frame: pd.DataFrame,
    *,
    y_scale: float,
    n_t: int,
    n_x: int,
    grid: Sequence[float] = LAMBDA_GRID,
) -> Tuple[float, pd.DataFrame]:
    """Choose ``lambda`` by leave-one-isotherm-out, preferring smoother fits.

    Among all values whose held-out error is within
    :data:`SELECTION_TOLERANCE` of the best, the **largest** (smoothest) is
    taken. When several settings fit comparably, the more conservative one
    is less likely to have chased noise into a data-sparse region.

    Returns:
        ``(chosen_lambda, search_table)``. Falls back to the grid median
        when no fold is usable, with the reason recorded in the table.
    """
    folds = _select_folds(frame["_isotherm"])
    rows: List[Dict[str, Any]] = []
    if not folds:
        fallback = float(np.median(grid))
        logger.warning(
            "Not enough populated isotherms for leave-one-isotherm-out "
            "(need %d with >=%d rows); falling back to lambda=%g",
            MIN_FOLDS, MIN_ROWS_PER_FOLD, fallback,
        )
        rows.append({"lambda": fallback, "loio_median_abs_error": float("nan"),
                     "n_folds": 0, "note": "insufficient isotherms; fallback"})
        return fallback, pd.DataFrame(rows)

    for lam in grid:
        error = _loio_error(frame, lam, folds, y_scale=y_scale, n_t=n_t, n_x=n_x)
        rows.append({"lambda": float(lam), "loio_median_abs_error": error,
                     "n_folds": len(folds), "note": ""})
    table = pd.DataFrame(rows)

    usable = table.dropna(subset=["loio_median_abs_error"])
    if usable.empty:
        fallback = float(np.median(grid))
        logger.warning("Every lambda failed to score; falling back to %g", fallback)
        return fallback, table
    best = float(usable["loio_median_abs_error"].min())
    within = usable[usable["loio_median_abs_error"] <= best * (1.0 + SELECTION_TOLERANCE)]
    return float(within["lambda"].max()), table


# ==============================================================================
# Cleaner
# ==============================================================================

class RobustTVCleaner:
    """Robust total-variation surface cleaner, fitted from ternary data alone.

    Fits **one surface per system** from ``temperature_C``,
    ``solute_1_wt_pct`` and ``solute_2_wt_pct``, and returns a binary verdict
    per row. No binary saturation data is read anywhere in this class - see
    the module docstring for why an earlier version that anchored to the
    binary edges was measurably wrong in a data-sparse high-temperature
    region, and structurally risked sharing an assumption with one of the
    downstream modules (LDPC) this project ablates.

    **The pool is cleaned whole, before it is split.** ``clean()`` is meant
    to be handed the training and test rows concatenated. Fitting the
    surface on the low-temperature rows only and then scoring the
    high-temperature rows against it means scoring them against an
    extrapolation, and the extrapolation error lands on the data as though
    the data were wrong: on KCl-NaCl-H2O, whose test set runs from 50 C to
    200 C while training stops at 50 C, that mechanism alone flagged 149 of
    356 test rows. Fitting the whole pool first drops that to a handful.
    This is safe for the reason the reported metric makes it safe -
    ``test_full_r2`` is computed from predictions and observations only, it
    never reads a cleaning column, and no test row ever enters training - so
    the surface having seen the test temperatures cannot leak into any
    number the study reports. ``--fit-scope train_only`` keeps the old
    behaviour available as a comparison.

    **Distance from the surface is the criterion, for everything.** A row
    far from the fitted surface is removed whether it is a transcription
    error, a metastable state, or a second physical branch - these models
    are single-valued in ``(T, x)``, and a second value at the same
    condition is not learnable and only pollutes the fit. The scale comes
    from held-out isotherms and cross-source reproducibility; see
    :mod:`barc.screening.thresholds`.
    """

    method_id = "robust_tv"
    display_name = "Robust TV surface (ternary data only)"
    is_model_based = True

    def __init__(self, *, policy: Optional[ThresholdPolicy] = None) -> None:
        self.policy = policy or ThresholdPolicy()

    def clean(
        self,
        frame: pd.DataFrame,
        *,
        system_id: str,
        reference: Optional[pd.DataFrame] = None,
    ) -> CleaningResult:
        """Fit on ``reference`` (or ``frame``) and judge the rows of ``frame``.

        Uses only ``temperature_C``, ``solute_1_wt_pct`` and
        ``solute_2_wt_pct`` from either argument, plus
        ``verified_source_reference`` when estimating reproducibility. Any
        other column present (``solid_phase_standardized``, ``row_id``, ...)
        is carried through untouched in the output but never read.

        Args:
            frame: Rows to judge. Normally the full pool - training and test
                concatenated, before any split.
            system_id: Which ternary system these rows belong to. Carried
                for interface parity with the other cleaners and for
                logging; nothing here is looked up by it.
            reference: Rows to fit on when they differ from the rows being
                judged. ``None`` - the intended usage - fits on ``frame``
                itself, which for a full pool is the whole data set.

        Returns:
            A :class:`CleaningResult` whose frame carries
            ``cleaning_status``, ``cleaning_rule``, ``cleaning_reason`` and
            the evidence columns behind them.

        Raises:
            ValueError: If required columns are missing or nothing is usable.
        """
        validate_frame(frame, who=f"{self.method_id}/{system_id}")
        out = frame.copy()
        invalid = hard_invalid_mask(out)
        fit_source = frame if reference is None else reference
        validate_frame(fit_source, who=f"{self.method_id}/{system_id}/reference")

        fit_rows = fit_source.loc[~hard_invalid_mask(fit_source)].copy()
        if len(fit_rows) < 12:
            raise ValueError(
                f"{system_id}: only {len(fit_rows)} usable rows to fit a "
                "tensor-spline surface on"
            )
        fit_rows["_isotherm"] = (
            (fit_rows["temperature_C"] / ISOTHERM_ROUNDING_C).round() * ISOTHERM_ROUNDING_C
        )

        T_fit = fit_rows["temperature_C"].to_numpy(dtype=np.float64)
        x_fit = fit_rows["solute_1_wt_pct"].to_numpy(dtype=np.float64)
        y_fit = fit_rows["solute_2_wt_pct"].to_numpy(dtype=np.float64)
        y_scale = max(float(np.ptp(y_fit)), 10.0)
        n_t, n_x = choose_basis(len(fit_rows), int(fit_rows["_isotherm"].nunique()))
        lam, search = select_lambda(fit_rows, y_scale=y_scale, n_t=n_t, n_x=n_x)

        model = _fit_once(
            T_fit, x_fit, y_fit, lam,
            t_min=float(T_fit.min()), t_max=float(T_fit.max()),
            x_min=float(x_fit.min()), x_max=float(x_fit.max()),
            y_scale=y_scale, max_iter=MAX_ITER_FINAL, n_t=n_t, n_x=n_x,
        )

        T = pd.to_numeric(out["temperature_C"], errors="coerce").to_numpy(dtype=np.float64)
        x = pd.to_numeric(out["solute_1_wt_pct"], errors="coerce").to_numpy(dtype=np.float64)
        y = pd.to_numeric(out["solute_2_wt_pct"], errors="coerce").to_numpy(dtype=np.float64)
        T_safe, x_safe = np.nan_to_num(T, nan=0.0), np.nan_to_num(x, nan=0.0)
        prediction = predict(model, T_safe, x_safe)
        residual = y - prediction

        # -- the two measured scales ----------------------------------------
        loio_median = float(
            search.loc[np.isclose(search["lambda"], lam), "loio_median_abs_error"].iloc[0]
        ) if (search["lambda"] == lam).any() else float("nan")
        if np.isfinite(loio_median) and loio_median > 0.0:
            sigma_loio = MAD_TO_SIGMA * loio_median
            sigma_loio_source = "leave_one_isotherm_out_median_abs_error"
        else:
            in_sample = y_fit - predict(model, T_fit, x_fit)
            sigma_loio = MAD_TO_SIGMA * float(np.median(np.abs(in_sample)))
            sigma_loio_source = "in_sample_median_abs_residual (LOIO unavailable)"
            logger.warning(
                "%s/%s: leave-one-isotherm-out produced no usable error, so the "
                "surface term of the threshold is in-sample and optimistic.",
                self.method_id, system_id,
            )
        repro = estimate_reproducibility_sigma(fit_rows)
        threshold = self.policy.resolve(
            sigma_loio_wt_pct=sigma_loio, sigma_repro_wt_pct=repro.sigma_wt_pct,
        )

        # -- the verdict ------------------------------------------------------
        limit = threshold.value_wt_pct
        too_far = np.isfinite(residual) & (np.abs(residual) > limit)
        excluded = invalid | too_far

        rule = np.where(invalid, "invalid",
                        np.where(too_far, "surface_outlier", "")).astype(object)
        reason = np.full(len(out), "", dtype=object)
        reason[invalid] = "non-finite, negative, or a composition summing past 100 wt%"
        far_only = too_far & ~invalid
        reason[far_only] = [
            f"{abs(r):.2f} wt% from the fitted surface, past the "
            f"{limit:.2f} wt% threshold "
            f"(k={threshold.coverage_factor:g} * sqrt("
            f"{threshold.sigma_loio_wt_pct:.3f}^2 + "
            f"{threshold.sigma_repro_wt_pct:.3f}^2))"
            for r in residual[far_only]
        ]

        out["rtv_prediction_wt_pct"] = np.where(invalid, np.nan, prediction)
        out["rtv_residual_wt_pct"] = np.where(invalid, np.nan, residual)
        out["rtv_threshold_wt_pct"] = np.where(invalid, np.nan, limit)
        out["cleaning_invalid"] = invalid
        attach_status(out, excluded=excluded, rule=rule, reason=reason)

        conflicts = count_condition_conflicts(
            out.loc[~excluded], tolerance_wt_pct=max(3.0 * repro.sigma_wt_pct, 0.5),
        )
        diagnostics = {
            "median_abs_residual_wt_pct": float(np.nanmedian(np.abs(residual[~invalid])))
            if (~invalid).any() else float("nan"),
            "loio_median_abs_error_wt_pct": loio_median,
            "sigma_loio_source": sigma_loio_source,
            "fitted_on": "reference" if reference is not None else "self",
            "n_fit_rows": int(len(fit_rows)),
            "n_basis_T": n_t, "n_basis_x": n_x,
            "used_columns": ["temperature_C", "solute_1_wt_pct", "solute_2_wt_pct"],
            "n_excluded": int(excluded.sum()),
            "n_excluded_invalid": int(invalid.sum()),
            "n_excluded_surface_outlier": int(far_only.sum()),
            "excluded_fraction": float(np.mean(excluded)),
            "residual_conflicts_after_cleaning": conflicts,
            **threshold.as_dict(),
            **repro.as_dict(),
        }
        logger.info(
            "%s/%s: lambda=%g, basis=%dx%d, threshold=%.3f wt%% "
            "(k=%g, sigma_LOIO=%.3f, sigma_R=%.3f), %d/%d rows excluded",
            self.method_id, system_id, lam, n_t, n_x, limit,
            threshold.coverage_factor, threshold.sigma_loio_wt_pct,
            threshold.sigma_repro_wt_pct, int(excluded.sum()), len(out),
        )
        return CleaningResult(
            frame=out, method=self.method_id,
            params={
                "lambda": lam, "n_basis_T": n_t, "n_basis_x": n_x,
                "threshold_policy": self.policy.describe(),
            },
            diagnostics=diagnostics,
        )
