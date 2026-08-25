# -*- coding: utf-8 -*-
"""LDPC v2: boundary correction in reduced (binary-limit normalised) coordinates.

Why this replaces ``ConformingCorrectedModel``
----------------------------------------------
The vendored implementation adds

    y = y_base + delta_L * exp(-k * |w - w_L|) + delta_R * exp(-k * |w_R - w|)

with the distances measured in units of ``std(w_input)``.  Two things go wrong
once the base surface is extrapolated far outside the fitting temperature
range:

1. The *length scale* of the correction (``std(w_input)`` / k) is a property of
   how densely the literature happens to have sampled compositions.  It has no
   relation to the width of the isotherm being corrected, which grows with
   temperature.
2. More importantly, the *functional form* is wrong.  Far outside the fitting
   range the base surface fails by an **amplitude** error - the whole isotherm
   is scaled wrongly - not by a boundary-layer error.  The correction that is
   needed is therefore proportional to ``y_base(w)`` along the entire isotherm,
   whereas an additive exponential decay removes the error only next to the
   anchor and leaves a non-physical hump behind it.

This module fixes both by working in reduced coordinates

    u = w_input / w_input_sat(T)        in [0, 1]
    v = w_output / w_output_sat(T)      in [0, 1]

in which the binary limits become ``v(u=0) = 1`` and ``v(u=1) = 0`` for every
temperature by construction, and in which the ternary saturation curve of the
systems studied here is close to temperature invariant.

Two modes are provided:

``"lift"``
    Minimal change.  Keeps the additive structure of the original but measures
    distance in ``u`` and blends linearly:
    ``y = y_base + delta_L * (1 - u) + delta_R * u``.
    This is the Dirichlet lift in reduced coordinates: the teachers supply the
    chord, the network supplies the curvature about it.

``"shrink"``  (default, recommended)
    Multiplicative.  The network supplies a *shape* ``s(u)``, the teachers
    supply the scale, and the shape is shrunk towards a temperature invariant
    reference shape ``phi(u)`` in proportion to how far it has drifted from it:

        y = w_output_sat(T) * [ lam(T) * s(T, u) + (1 - lam(T)) * phi(u) ]

    ``phi`` and its residual spread ``sigma_phi`` are estimated from the real
    fitting rows of the current fold only.  ``lam`` is a precision weight
    computed from the model itself - **no hyper-parameter, no held-out data,
    no test data**:

        drift(T)   = mean_u | s(T, u) - phi(u) |
        excess(T)  = max(0, drift(T) - sigma_phi)
        lam(T)     = sigma_phi^2 / (sigma_phi^2 + excess(T)^2)

    Inside the fitting range the network reproduces the data, drift is at the
    level of the data's own scatter about ``phi``, ``excess`` is ~0 and
    ``lam`` -> 1.  Where the network has wandered further from the invariant
    shape than the real data ever does, ``lam`` -> 0 and the prediction falls
    back to the physics-only surface.

Both modes clamp the output at zero.  In ``"shrink"`` mode the clamp never
binds and the corrected isotherms are monotone by construction whenever ``s``
and ``phi`` are.

Provenance
----------
``describe()`` returns the manifest fields to be written into ``records``.  The
field names deliberately differ from the old ``decay_rate`` / ``correction_decay``
so that old and new runs cannot be silently mixed.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

VALID_MODES = ("lift", "shrink")
_EPS = 1e-9


# ==============================================================================
# Temperature invariant reference shape phi(u)
# ==============================================================================

class InvariantShape:
    """Monotone reference shape ``phi(u)`` of the normalised isotherm.

    Fitted on real fitting rows only.  Synthetic rows must never be passed in:
    the whole point of ``phi`` is that it is an empirical statement about
    measured data, used to judge how far the network (which was partly trained
    on synthetic labels) has drifted.

    Attributes:
        u_knots: Knot positions in reduced composition.
        v_knots: Knot values, forced non-increasing with ``phi(0)=1``,
            ``phi(1)=0``.
        sigma: Residual standard deviation of the fitting rows about ``phi``,
            in reduced ``v`` units.  This is the scale against which drift of
            the network's shape is judged.
        n_rows: Number of rows used.
    """

    def __init__(self, u_knots: np.ndarray, v_knots: np.ndarray,
                 sigma: float, n_rows: int) -> None:
        self.u_knots = np.asarray(u_knots, dtype=float)
        self.v_knots = np.asarray(v_knots, dtype=float)
        self.sigma = float(sigma)
        self.n_rows = int(n_rows)

    @classmethod
    def fit(
        cls,
        T: np.ndarray,
        w_input: np.ndarray,
        w_output: np.ndarray,
        input_teacher: Callable,
        output_teacher: Callable,
        n_bins: int = 15,
        min_per_bin: int = 3,
    ) -> "InvariantShape":
        """Fit ``phi`` from measured ternary rows.

        Args:
            T: Temperatures (deg C) of the real fitting rows.
            w_input: Input-solute mass fractions (wt%).
            w_output: Output-solute mass fractions (wt%).
            input_teacher: ``f(T[:, None]) -> w_input_sat`` binary teacher.
            output_teacher: ``f(T[:, None]) -> w_output_sat`` binary teacher.
            n_bins: Number of equal-width bins in ``u``.
            min_per_bin: Minimum rows for a bin to contribute a knot.

        Returns:
            Fitted :class:`InvariantShape`.

        Raises:
            ValueError: If fewer than two interior knots can be formed.
        """
        T = np.asarray(T, dtype=float).ravel()
        w_in = np.asarray(w_input, dtype=float).ravel()
        w_out = np.asarray(w_output, dtype=float).ravel()

        w_sat = _teach(input_teacher, T)
        y_sat = _teach(output_teacher, T)
        u = np.clip(w_in / np.maximum(w_sat, _EPS), 0.0, 1.0)
        v = w_out / np.maximum(y_sat, _EPS)

        edges = np.linspace(0.0, 1.0, n_bins + 1)
        idx = np.clip(np.digitize(u, edges) - 1, 0, n_bins - 1)
        u_k, v_k = [0.0], [1.0]
        for b in range(n_bins):
            mask = idx == b
            if int(mask.sum()) >= min_per_bin:
                u_k.append(0.5 * (edges[b] + edges[b + 1]))
                v_k.append(float(np.median(v[mask])))
        u_k.append(1.0)
        v_k.append(0.0)
        if len(u_k) < 4:
            raise ValueError(
                f"InvariantShape.fit: only {len(u_k) - 2} interior knots formed; "
                "not enough fitting rows to define the reference shape"
            )

        u_k = np.asarray(u_k, dtype=float)
        v_k = np.minimum.accumulate(np.asarray(v_k, dtype=float))
        u_k, keep = np.unique(u_k, return_index=True)
        v_k = v_k[keep]

        shape = cls(u_k, v_k, sigma=1.0, n_rows=int(T.size))
        residual = v - shape(u)
        shape.sigma = float(np.std(residual))
        return shape

    def __call__(self, u: np.ndarray) -> np.ndarray:
        """Evaluate ``phi`` at reduced composition ``u``."""
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        return np.interp(u, self.u_knots, self.v_knots)

    def describe(self) -> Dict[str, Any]:
        """Manifest entry."""
        return {
            "n_knots": int(self.u_knots.size),
            "n_rows_fitted": self.n_rows,
            "sigma_phi_reduced": round(self.sigma, 6),
            "u_knots": [round(float(x), 4) for x in self.u_knots],
            "v_knots": [round(float(x), 4) for x in self.v_knots],
        }


# ==============================================================================
# Corrector
# ==============================================================================

class ReducedCoordinateCorrector:
    """Boundary correction in reduced coordinates.

    Works in physical units and is model agnostic: it only needs a callable
    that maps ``(N, 2)`` arrays of physical ``[T, w_input]`` to physical
    ``w_output``.  Wrap a torch model with
    :func:`~src.barc.boundary_anchoring.make_predict_fn` before passing it in.

    Attributes:
        base_predict: ``f(X_phys) -> y_phys``.
        input_teacher: ``f(T[:, None]) -> w_input_sat``.
        output_teacher: ``f(T[:, None]) -> w_output_sat``.
        mode: ``'lift'`` or ``'shrink'``.
        shape: Reference shape, required in ``'shrink'`` mode.
        min_amplitude_ratio: In ``'shrink'`` mode the network's shape is only
            used where ``y_base(T, 0) - y_base(T, w_sat)`` exceeds this
            fraction of ``w_output_sat(T)``; otherwise the shape is
            ill-conditioned and ``lam`` is set to 0.  Guards against the
            division blowing up when a generator has collapsed the base
            surface to ~0 at high temperature.
    """

    def __init__(
        self,
        base_predict: Callable[[np.ndarray], np.ndarray],
        input_teacher: Callable,
        output_teacher: Callable,
        mode: str = "shrink",
        shape: Optional[InvariantShape] = None,
        min_amplitude_ratio: float = 0.2,
        lam_grid_n_T: int = 80,
        lam_grid_n_u: int = 41,
        T_grid_range: Optional[Tuple[float, float]] = None,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got '{mode}'")
        if mode == "shrink" and shape is None:
            raise ValueError("mode='shrink' requires a fitted InvariantShape")

        self.base_predict = base_predict
        self.input_teacher = input_teacher
        self.output_teacher = output_teacher
        self.mode = mode
        self.shape = shape
        self.min_amplitude_ratio = float(min_amplitude_ratio)
        self._lam_grid_n_T = int(lam_grid_n_T)
        self._lam_grid_n_u = int(lam_grid_n_u)
        self._T_grid_range = T_grid_range
        self._lam_T: Optional[np.ndarray] = None
        self._lam_v: Optional[np.ndarray] = None
        self._drift: Optional[np.ndarray] = None

    # -- internals ---------------------------------------------------------

    def _anchors(self, T: np.ndarray) -> Tuple[np.ndarray, np.ndarray,
                                               np.ndarray, np.ndarray]:
        """Return ``(w_sat, y_sat, base(T, 0), base(T, w_sat))``."""
        w_sat = _teach(self.input_teacher, T)
        y_sat = _teach(self.output_teacher, T)
        b0 = np.asarray(self.base_predict(np.c_[T, np.zeros_like(T)]), float).ravel()
        bR = np.asarray(self.base_predict(np.c_[T, w_sat]), float).ravel()
        return w_sat, y_sat, b0, bR

    def _normalised_shape(self, T: np.ndarray, u: np.ndarray
                          ) -> Tuple[np.ndarray, np.ndarray]:
        """Network shape ``s(T, u)`` in ``[0, 1.5]`` plus a conditioning mask."""
        w_sat, y_sat, b0, bR = self._anchors(T)
        amplitude = b0 - bR
        ok = amplitude > self.min_amplitude_ratio * np.maximum(y_sat, _EPS)
        y_b = np.asarray(
            self.base_predict(np.c_[T, np.clip(u, 0.0, 1.0) * w_sat]), float
        ).ravel()
        s = np.where(ok, (y_b - bR) / np.where(ok, amplitude, 1.0), 0.0)
        return np.clip(s, 0.0, 1.5), ok

    def calibrate(self, T_min: float, T_max: float,
                  fit_T_range: Optional[Tuple[float, float]] = None) -> None:
        """Build ``lam(T)`` over ``[T_min, T_max]``.

        Uses only the base model, the teachers and ``self.shape``.  Must be
        called once before :meth:`predict` in ``'shrink'`` mode; the range
        should cover every temperature that will later be predicted.

        Args:
            T_min: Lower end of the prediction range (deg C).
            T_max: Upper end of the prediction range (deg C).
            fit_T_range: Optional ``(T_fit_min, T_fit_max)``.  Inside it
                ``lam`` is pinned to 1: within the fitting range the network is
                supported by measured data by construction, so there is nothing
                to shrink towards.  This changes nothing outside the range and
                only guards against the drift estimate being noisy at the very
                edges of the fitting data.
        """
        if self.mode != "shrink":
            return
        T_axis = np.linspace(float(T_min), float(T_max), self._lam_grid_n_T)
        u_axis = np.linspace(0.0, 1.0, self._lam_grid_n_u)
        TT, UU = np.meshgrid(T_axis, u_axis, indexing="ij")
        s, ok = self._normalised_shape(TT.ravel(), UU.ravel())
        s = s.reshape(TT.shape)
        ok = ok.reshape(TT.shape)
        drift = np.mean(np.abs(s - self.shape(UU)), axis=1)
        drift = np.where(ok.any(axis=1), drift, np.inf)
        excess = np.maximum(0.0, drift - self.shape.sigma)
        sig2 = self.shape.sigma ** 2
        lam = sig2 / (sig2 + excess ** 2)
        if fit_T_range is not None:
            lo, hi = float(fit_T_range[0]), float(fit_T_range[1])
            lam = np.where((T_axis >= lo) & (T_axis <= hi), 1.0, lam)
        self._lam_T = T_axis
        self._lam_v = lam
        self._drift = drift
        logger.debug(
            "LDPC v2 calibrated: sigma_phi=%.4f, lam(T_min)=%.3f, lam(T_max)=%.3f",
            self.shape.sigma, self._lam_v[0], self._lam_v[-1],
        )

    def _lam(self, T: np.ndarray) -> np.ndarray:
        if self._lam_T is None:
            raise RuntimeError("calibrate() must be called before predict()")
        return np.interp(T, self._lam_T, self._lam_v)

    # -- public ------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Corrected prediction in physical units.

        Args:
            X: ``(N, 2)`` array of ``[T (deg C), w_input (wt%)]``.

        Returns:
            ``(N,)`` array of corrected ``w_output`` (wt%), clamped at 0.
        """
        X = np.asarray(X, dtype=float).reshape(-1, 2)
        T, w = X[:, 0], X[:, 1]
        w_sat, y_sat, b0, bR = self._anchors(T)
        u = np.clip(w / np.maximum(w_sat, _EPS), 0.0, 1.0)

        if self.mode == "lift":
            y_base = np.asarray(self.base_predict(X), float).ravel()
            y = y_base + (y_sat - b0) * (1.0 - u) + (0.0 - bR) * u
        else:
            amplitude = b0 - bR
            ok = amplitude > self.min_amplitude_ratio * np.maximum(y_sat, _EPS)
            y_base = np.asarray(self.base_predict(X), float).ravel()
            s = np.clip(
                np.where(ok, (y_base - bR) / np.where(ok, amplitude, 1.0), 0.0),
                0.0, 1.5,
            )
            lam = self._lam(T) * ok
            y = y_sat * (lam * s + (1.0 - lam) * self.shape(u))

        return np.maximum(y, 0.0)

    def describe(self) -> Dict[str, Any]:
        """Manifest entry for ``records``."""
        out: Dict[str, Any] = {
            "ldpc_version": "v2_reduced_coordinates",
            "correction_space": "u = w_input / w_input_sat(T)",
            "correction_mode": self.mode,
            "output_clamped_at_zero": True,
        }
        if self.mode == "shrink":
            out["min_amplitude_ratio"] = self.min_amplitude_ratio
            out["shape"] = self.shape.describe()
            if self._lam_v is not None:
                out["lam_min"] = round(float(np.min(self._lam_v)), 4)
                out["lam_max"] = round(float(np.max(self._lam_v)), 4)
                out["lam_at_T_max"] = round(float(self._lam_v[-1]), 4)
                out["drift_at_T_max_reduced"] = round(float(self._drift[-1]), 4)
        return out


# ==============================================================================
# Helpers
# ==============================================================================

def _teach(teacher: Callable, T: np.ndarray) -> np.ndarray:
    """Evaluate a binary teacher on a 1-D temperature array."""
    T = np.asarray(T, dtype=float).ravel()
    out = teacher(T.reshape(-1, 1))
    return np.asarray(out, dtype=float).ravel()


def build_corrector(
    base_predict: Callable[[np.ndarray], np.ndarray],
    *,
    input_teacher: Callable,
    output_teacher: Callable,
    fit_T: np.ndarray,
    fit_w_input: np.ndarray,
    fit_w_output: np.ndarray,
    predict_T_min: float,
    predict_T_max: float,
    mode: str = "shrink",
) -> ReducedCoordinateCorrector:
    """One-call construction, mirroring ``wrap_with_ldpc``.

    ``fit_*`` must be the **real** rows of the current training fold - not the
    synthetic rows, not the validation rows, and obviously not the test rows.
    """
    shape = None
    if mode == "shrink":
        shape = InvariantShape.fit(
            fit_T, fit_w_input, fit_w_output, input_teacher, output_teacher
        )
    corrector = ReducedCoordinateCorrector(
        base_predict=base_predict,
        input_teacher=input_teacher,
        output_teacher=output_teacher,
        mode=mode,
        shape=shape,
    )
    corrector.calibrate(
        predict_T_min, predict_T_max,
        fit_T_range=(float(np.min(fit_T)), float(np.max(fit_T))) if mode == "shrink" else None,
    )
    return corrector
