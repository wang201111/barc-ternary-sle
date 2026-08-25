# -*- coding: utf-8 -*-
"""LDPC wrapping, shared by every arm that uses boundary anchoring.

v2 uses :func:`barc.reduced_coordinates.build_corrector` which works in physical units
(no scaler needed for the corrector itself). The corrector IS the predict
function; it is not a model to be further wrapped.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict

import numpy as np

logger = logging.getLogger(__name__)


def wrap_with_ldpc_v2(
    base_model: Any,
    *,
    input_teacher: Any,
    output_teacher: Any,
    x_scaler: Any,
    y_scaler: Any,
    device: str,
    fit_T: np.ndarray,
    fit_w_input: np.ndarray,
    fit_w_output: np.ndarray,
    predict_T_min: float,
    predict_T_max: float,
    mode: str = "shrink",
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a v2 reduced-coordinate LDPC corrector as a physical-units predict_fn.

    Args:
        base_model: Standardised-space PyTorch module.
        input_teacher: Binary teacher ``f(T) -> w_input_sat``.
        output_teacher: Binary teacher ``f(T) -> w_output_sat``.
        x_scaler: Fitted input scaler (used to build the base predict fn).
        y_scaler: Fitted output scaler (used to build the base predict fn).
        device: Device string.
        fit_T: Real training temperatures, shape (N,).
        fit_w_input: Real training w_input values, shape (N,).
        fit_w_output: Real training w_output targets, shape (N,).
        predict_T_min: Lower temperature bound for calibration.
        predict_T_max: Upper temperature bound for calibration.
        mode: ``'shrink'`` or ``'lift'``.

    Returns:
        A callable ``(X_phys: ndarray) -> y_phys: ndarray``.
    """
    from barc.reduced_coordinates import build_corrector  # noqa: WPS433

    base_predict_fn = make_predict_fn(base_model, x_scaler, y_scaler, device)
    corrector = build_corrector(
        base_predict_fn,
        input_teacher=input_teacher,
        output_teacher=output_teacher,
        fit_T=fit_T,
        fit_w_input=fit_w_input,
        fit_w_output=fit_w_output,
        predict_T_min=predict_T_min,
        predict_T_max=predict_T_max,
        mode=mode,
    )
    return corrector.predict


def make_predict_fn(
    model: Any,
    x_scaler: Any,
    y_scaler: Any,
    device: str,
    *,
    batch_size: int = 20000,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a physical-units prediction function from a standardised model.

    The batching matters for the LDPC path: the correction loops over unique
    temperatures, so handing it a 100x100 evaluation grid in one call is both
    correct and far cheaper than per-row calls, while very large grids are still
    split to keep peak memory bounded.
    """
    import torch  # noqa: WPS433

    def predict_fn(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
        outputs = []
        model.eval()
        with torch.no_grad():
            for start in range(0, len(X), batch_size):
                chunk = X[start : start + batch_size]
                tensor = torch.FloatTensor(x_scaler.transform(chunk)).to(device)
                scaled = model(tensor).cpu().numpy()
                outputs.append(y_scaler.inverse_transform(scaled).ravel())
        result = np.concatenate(outputs) if outputs else np.zeros(0)
        if not np.all(np.isfinite(result)):
            raise RuntimeError("Prediction produced non-finite values")
        return result

    return predict_fn


def describe_ldpc_v2(mode: str, teachers: Any) -> Dict[str, Any]:
    """Manifest entry describing the v2 correction configuration."""
    return {
        "ldpc_version": "v2_reduced_coordinates",
        "mode": mode,
        "teachers": teachers.describe(),
    }


def wrap_with_ldpc(*args: Any, **kwargs: Any) -> Any:
    """Removed. Raises to catch any stale call site."""
    raise RuntimeError(
        "LDPC v1 (wrap_with_ldpc) has been removed. Use wrap_with_ldpc_v2."
    )
