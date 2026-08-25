# -*- coding: utf-8 -*-
"""Binary boundary teachers used by LDPC.

LDPC anchors the ternary surface at two places:

* the **left** boundary ``w_input = 0``, where the output solute reaches its
  binary saturation, and
* the **right** boundary ``w_output = 0``, where the input solute reaches its
  binary saturation.

Two sources of boundary knowledge are supported, and which one is used changes
what the experiment is allowed to claim:

``independent_binary``
    A pretrained :class:`BinaryPredictor` (or a PCHIP fit of the raw binary
    dataset). The boundary information is genuinely external to the ternary
    tables, so no test row has to be removed.

``ternary_edge``
    A PCHIP fit of the ``w = 0`` rows of the ternary tables. This is the only
    option for MgSO4-H2O, and it means the teacher has seen ternary rows. Every
    boundary row must then be excluded from the reported metrics, which is what
    :func:`protocol_data.build_evaluation_sets` does.

Both sources expose the same duck-typed interface used by the vendored LDPC and
physics-evaluation code: ``model(X)`` and ``model.predict(X)`` accept an array
of shape ``[N, 1]`` holding temperatures and return ``[N, 1]`` saturation mass
fractions.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from barc import bootstrap  # noqa: F401  installs the vendor path
import pandas as pd
from scipy.interpolate import PchipInterpolator

from barc.protocol_data import SystemSpec

logger = logging.getLogger(__name__)

BOUNDARY_SOURCE_INDEPENDENT = "independent_binary"
BOUNDARY_SOURCE_TERNARY_EDGE = "ternary_edge"
VALID_BOUNDARY_SOURCES = (BOUNDARY_SOURCE_INDEPENDENT, BOUNDARY_SOURCE_TERNARY_EDGE)


# ==============================================================================
# PCHIP boundary teacher
# ==============================================================================

class PchipBoundaryTeacher:
    """Shape-preserving interpolator of a binary saturation curve.

    PCHIP is used rather than a spline or a network because it does not
    overshoot between knots: a boundary teacher that oscillates would inject
    artefacts straight into the LDPC correction.

    Outside the fitted temperature range the curve is held at its end value
    rather than extrapolated. Silent polynomial extrapolation of a saturation
    curve to 600 C is exactly the failure the protocol is meant to avoid;
    :attr:`T_min` / :attr:`T_max` let callers exclude those temperatures.

    Attributes:
        T_min: Lowest fitted temperature.
        T_max: Highest fitted temperature.
        n_points: Number of aggregated knots.
        source: Human-readable provenance string.
    """

    def __init__(
        self,
        temperatures: np.ndarray,
        saturations: np.ndarray,
        *,
        source: str,
    ) -> None:
        T = np.asarray(temperatures, dtype=np.float64).ravel()
        y = np.asarray(saturations, dtype=np.float64).ravel()

        if T.shape != y.shape:
            raise ValueError("Temperature and saturation arrays must match in shape")
        finite = np.isfinite(T) & np.isfinite(y)
        T, y = T[finite], y[finite]
        if len(T) < 3:
            raise ValueError(
                f"A boundary teacher needs at least 3 finite points, got {len(T)} "
                f"(source: {source})"
            )

        # Collapse replicate temperatures by median before interpolating.
        aggregated = (
            pd.DataFrame({"T": T, "y": y})
            .groupby("T", as_index=False)["y"]
            .median()
            .sort_values("T")
        )
        self._T = aggregated["T"].to_numpy(dtype=np.float64)
        self._y = aggregated["y"].to_numpy(dtype=np.float64)
        self._interp = PchipInterpolator(self._T, self._y, extrapolate=False)

        self.T_min = float(self._T[0])
        self.T_max = float(self._T[-1])
        self.n_points = int(len(self._T))
        self.source = source

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict saturation mass fraction at the given temperatures.

        Args:
            X: Array of shape ``[N, 1]`` or ``[N]`` holding temperatures in C.

        Returns:
            Array of shape ``[N, 1]``.
        """
        T = np.asarray(X, dtype=np.float64).reshape(-1)
        y = self._interp(T)
        # Hold the end values outside the fitted range instead of returning NaN,
        # so a caller that forgot the window guard gets a flat (obviously wrong)
        # curve rather than a silent NaN cascade.
        y = np.where(T < self.T_min, self._y[0], y)
        y = np.where(T > self.T_max, self._y[-1], y)
        if not np.all(np.isfinite(y)):
            raise RuntimeError(
                f"Boundary teacher produced non-finite values (source: {self.source})"
            )
        return y.reshape(-1, 1)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.predict(X)

    def describe(self) -> Dict[str, Any]:
        """Return provenance metadata for the run manifest."""
        return {
            "kind": "pchip",
            "source": self.source,
            "n_points": self.n_points,
            "T_min": self.T_min,
            "T_max": self.T_max,
        }


class BinaryPredictorTeacher:
    """Thin adapter around the vendored :class:`BinaryPredictor`.

    The vendored class already exposes ``predict``/``__call__``; this wrapper
    only records provenance and the declared temperature support so that the
    two teacher kinds are interchangeable.
    """

    def __init__(
        self,
        predictor: Any,
        *,
        source: str,
        T_min: float,
        T_max: float,
    ) -> None:
        self._predictor = predictor
        self.source = source
        self.T_min = float(T_min)
        self.T_max = float(T_max)

    def predict(self, X: np.ndarray) -> np.ndarray:
        T = np.asarray(X, dtype=np.float64).reshape(-1, 1)
        y = np.asarray(self._predictor.predict(T), dtype=np.float64).reshape(-1, 1)
        if not np.all(np.isfinite(y)):
            raise RuntimeError(
                f"Binary predictor produced non-finite values (source: {self.source})"
            )
        return y

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.predict(X)

    def describe(self) -> Dict[str, Any]:
        return {
            "kind": "binary_predictor",
            "source": self.source,
            "T_min": self.T_min,
            "T_max": self.T_max,
        }


# ==============================================================================
# Construction
# ==============================================================================

@dataclass
class BoundaryTeachers:
    """The pair of teachers LDPC needs, plus their joint validity window.

    Attributes:
        input_teacher: ``f(T) -> w_input`` at input-solute saturation.
        output_teacher: ``f(T) -> w_output`` at output-solute saturation.
        source: Which construction route was used.
        T_min / T_max: Intersection of both teachers' temperature support.
        requires_boundary_row_exclusion: ``True`` when either teacher was fitted
            from ternary edge rows, in which case those rows must not appear in
            any reported metric.
    """

    input_teacher: Any
    output_teacher: Any
    source: str
    T_min: float
    T_max: float
    requires_boundary_row_exclusion: bool

    def describe(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "T_min": self.T_min,
            "T_max": self.T_max,
            "requires_boundary_row_exclusion": self.requires_boundary_row_exclusion,
            "input_teacher": self.input_teacher.describe(),
            "output_teacher": self.output_teacher.describe(),
        }


def _fit_edge_teacher(
    frame: pd.DataFrame,
    *,
    zero_column: str,
    value_column: str,
    tolerance: float,
    source: str,
) -> PchipBoundaryTeacher:
    """Fit a teacher from the rows where ``zero_column`` vanishes."""
    edge = frame.loc[frame[zero_column].to_numpy(dtype=np.float64) <= tolerance]
    if len(edge) < 3:
        raise ValueError(
            f"Only {len(edge)} edge rows available for {source}; cannot fit a "
            "boundary teacher. Supply an independent binary dataset instead."
        )
    return PchipBoundaryTeacher(
        edge["temperature_C"].to_numpy(dtype=np.float64),
        edge[value_column].to_numpy(dtype=np.float64),
        source=source,
    )


def _load_independent_teacher(
    solute: str,
    model_file: Optional[str],
    raw_file: Optional[str],
    binary_model_dir: Path,
    binary_raw_dir: Path,
    *,
    use_pretrained: bool = True,
) -> Any:
    """Load the pretrained predictor, falling back to a PCHIP of the raw data.

    Args:
        use_pretrained: When ``False``, skip the ``.pth`` predictor and fit a
            PCHIP of the raw binary dataset instead. This keeps the boundary
            teacher torch-free, which is what the protocol audit uses; it is
            also a legitimate sensitivity check, since the two routes are
            different smoothings of the same binary measurements.
    """
    if use_pretrained and model_file is not None:
        model_path = Path(binary_model_dir) / model_file
        if model_path.exists():
            # Imported lazily: the vendored predictor pulls in torch.
            from binary_predictor import BinaryPredictor  # noqa: WPS433

            predictor = BinaryPredictor.load(str(model_path))
            T_min, T_max = -40.0, 200.0
            if raw_file is not None:
                raw_path = Path(binary_raw_dir) / raw_file
                if raw_path.exists():
                    raw = pd.read_excel(raw_path)
                    T_min = float(raw.iloc[:, 0].min())
                    T_max = float(raw.iloc[:, 0].max())
            return BinaryPredictorTeacher(
                predictor,
                source=f"pretrained:{model_file}",
                T_min=T_min,
                T_max=T_max,
            )
        logger.warning(
            "Pretrained binary model %s not found; falling back to the raw dataset",
            model_path,
        )

    expected = []
    if model_file is not None:
        expected.append(str(Path(binary_model_dir) / model_file))
    if raw_file is not None:
        expected.append(str(Path(binary_raw_dir) / raw_file))

    if raw_file is None:
        raise FileNotFoundError(
            f"No independent binary source is available for {solute}. Expected "
            f"one of: {expected or '(none declared)'}. Drop the file in place, or "
            f"use boundary_source='{BOUNDARY_SOURCE_TERNARY_EDGE}' for this system."
        )
    raw_path = Path(binary_raw_dir) / raw_file
    if not raw_path.exists():
        raise FileNotFoundError(
            f"No {solute}-H2O binary source found. Expected one of: {expected}. "
            "The LDPC boundary teacher for this system cannot be built without it."
        )

    raw = pd.read_excel(raw_path)
    return PchipBoundaryTeacher(
        raw.iloc[:, 0].to_numpy(dtype=np.float64),
        raw.iloc[:, 1].to_numpy(dtype=np.float64),
        source=f"raw_binary:{raw_file}",
    )


def build_boundary_teachers(
    spec: SystemSpec,
    train_frame: pd.DataFrame,
    *,
    boundary_source: str = BOUNDARY_SOURCE_INDEPENDENT,
    binary_model_dir: Path,
    binary_raw_dir: Path,
    tolerance: float = 1e-9,
    use_pretrained: bool = True,
) -> BoundaryTeachers:
    """Construct the boundary teacher pair for one system.

    When ``boundary_source='independent_binary'`` but a system has no
    independent dataset for one solute (MgSO4-H2O), that single teacher falls
    back to the ternary edge and the boundary-row exclusion flag is raised for
    the whole system.

    Args:
        spec: System specification.
        train_frame: Training pool, used only for the edge-fitted route.
        boundary_source: One of :data:`VALID_BOUNDARY_SOURCES`.
        binary_model_dir: Directory holding the pretrained ``.pth`` predictors.
        binary_raw_dir: Directory holding the raw binary spreadsheets.
        tolerance: Zero-composition tolerance in wt%.
        use_pretrained: Prefer the pretrained ``.pth`` predictors over a PCHIP
            fit of the raw binary spreadsheets.

    Returns:
        A :class:`BoundaryTeachers` bundle.

    Raises:
        ValueError: If ``boundary_source`` is invalid.
    """
    if boundary_source not in VALID_BOUNDARY_SOURCES:
        raise ValueError(
            f"boundary_source must be one of {VALID_BOUNDARY_SOURCES}, "
            f"got '{boundary_source}'"
        )

    used_edge = False

    if boundary_source == BOUNDARY_SOURCE_TERNARY_EDGE:
        input_teacher = _fit_edge_teacher(
            train_frame,
            zero_column="solute_2_wt_pct",
            value_column="solute_1_wt_pct",
            tolerance=tolerance,
            source=f"ternary_edge:{spec.system_id}:w_{spec.output_solute}=0",
        )
        output_teacher = _fit_edge_teacher(
            train_frame,
            zero_column="solute_1_wt_pct",
            value_column="solute_2_wt_pct",
            tolerance=tolerance,
            source=f"ternary_edge:{spec.system_id}:w_{spec.input_solute}=0",
        )
        used_edge = True
    else:
        input_teacher = _load_independent_teacher(
            spec.input_solute,
            spec.input_binary_model,
            spec.input_binary_raw,
            binary_model_dir,
            binary_raw_dir,
            use_pretrained=use_pretrained,
        )
        if spec.output_binary_model is None and spec.output_binary_raw is None:
            logger.warning(
                "%s: no independent binary source for %s; the output boundary "
                "teacher is fitted from ternary edge rows and boundary rows will "
                "be excluded from all reported metrics.",
                spec.system_id,
                spec.output_solute,
            )
            output_teacher = _fit_edge_teacher(
                train_frame,
                zero_column="solute_1_wt_pct",
                value_column="solute_2_wt_pct",
                tolerance=tolerance,
                source=f"ternary_edge:{spec.system_id}:w_{spec.input_solute}=0",
            )
            used_edge = True
        else:
            output_teacher = _load_independent_teacher(
                spec.output_solute,
                spec.output_binary_model,
                spec.output_binary_raw,
                binary_model_dir,
                binary_raw_dir,
                use_pretrained=use_pretrained,
            )

    T_min = max(float(input_teacher.T_min), float(output_teacher.T_min))
    T_max = min(float(input_teacher.T_max), float(output_teacher.T_max))
    if T_max <= T_min:
        raise ValueError(
            f"{spec.system_id}: the two boundary teachers have no overlapping "
            f"temperature support ([{T_min}, {T_max}])"
        )

    logger.info(
        "%s: boundary teachers ready (source=%s, support=[%.1f, %.1f] C, "
        "boundary-row exclusion=%s)",
        spec.system_id,
        boundary_source,
        T_min,
        T_max,
        used_edge,
    )

    return BoundaryTeachers(
        input_teacher=input_teacher,
        output_teacher=output_teacher,
        source=boundary_source,
        T_min=T_min,
        T_max=T_max,
        requires_boundary_row_exclusion=used_edge,
    )
