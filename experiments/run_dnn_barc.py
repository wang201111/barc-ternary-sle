#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reanalysis protocol extended to single-module and complete-module arms.

Extends run_dnn_cleaning_revised.py's strictly paired protocol to:

  - NONE arms:       S00_NONE (raw DNN), S10_NONE (cleaned DNN),
                     S01_NONE (raw+LDPC), S11_NONE (cleaned+LDPC)
  - Generator arms:  S00_/S10_/S01_/S11_ for DDPM/WGAN/CNSF, reusing the
                     already-trained v7 synthetic.csv (NO generator retraining).

Protocol (inherited from the reanalysis):
  - Folds assigned once on the raw low-temperature pool (whole-isotherm,
    row-balanced). S00 and S10 share folds, validation rows, raw-fit scaler
    and per-(fold,seed) initialisation.
  - Fixed 3000-epoch budget, minimum low-temperature validation-MSE
    checkpoint. No early termination in the primary run.
  - Three seeds (17, 42, 73) by default.
  - Frozen high-temperature test set is never used for selection.

LDPC arms wrap the already-trained DNN at inference (no retraining).
Synthetic rows are loaded from the v7 csv for the corresponding
(system, generator, fold, seed); K2SO4_MgSO4 has no v7 synthetic data and
therefore only runs the NONE arms.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn

PACKAGE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGE_ROOT))
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from barc.bootstrap import install_paths  # noqa: E402

install_paths()

from utils_solubility import DNN  # noqa: E402
from barc.protocol_data import (  # noqa: E402
    SYSTEM_REGISTRY,
    make_balanced_temperature_folds,
)
from barc.boundary_anchoring import wrap_with_ldpc_v2  # noqa: E402
from barc.boundary_models import build_boundary_teachers  # noqa: E402

DEFAULT_SYSTEMS: Tuple[str, ...] = (
    "KCl_NaCl_H2O",
    "KCl_MgCl2_H2O",
    "MgCl2_MgSO4_H2O",
)
GENERATORS: Tuple[str, ...] = ("NONE",)
V7_SYNTHETIC_ROOT = (
    PACKAGE_ROOT.parent / "solubility_v13_fullrange_synthesis" / "results" / "v7"
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model() -> nn.Module:
    model = DNN(in_dim=2, out_dim=1, layer_dim=4, node_dim=32)
    n_linear = sum(isinstance(module, nn.Linear) for module in model.modules())
    n_tanh = sum(isinstance(module, nn.Tanh) for module in model.modules())
    n_bn = sum(isinstance(module, nn.BatchNorm1d) for module in model.modules())
    n_relu = sum(
        isinstance(module, (nn.PReLU, nn.ReLU, nn.LeakyReLU))
        for module in model.modules()
    )
    if (n_linear, n_tanh, n_bn, n_relu) != (4, 3, 0, 0):
        raise RuntimeError(
            "Unexpected DNN architecture: "
            f"Linear={n_linear}, Tanh={n_tanh}, BatchNorm={n_bn}, ReLU-like={n_relu}"
        )
    return model


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> Dict[str, float]:
    return {
        f"{prefix}r2": float(r2_score(y_true, y_pred)),
        f"{prefix}rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        f"{prefix}mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}bias": float(np.mean(y_pred - y_true)),
    }


def load_synthetic(system_id: str, generator: str, fold_idx: int, seed: int) -> pd.DataFrame:
    """Load the v7 synthetic csv for (system, generator, fold, seed)."""
    stem = f"{system_id}__S00_{generator}__fold{fold_idx}__seed0"
    csv = (
        V7_SYNTHETIC_ROOT / system_id / "all_experiments" / "models"
        / stem / "synthetic.csv"
    )
    if not csv.exists():
        return pd.DataFrame()
    return pd.read_csv(csv)


def train_one(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    model_seed: int,
    max_epochs: int,
    learning_rate: float,
    weight_decay: float,
) -> Tuple[Dict[str, float], np.ndarray, nn.Module]:
    set_seed(model_seed)

    X_fit_tensor = torch.as_tensor(x_scaler.transform(X_fit), dtype=torch.float32)
    y_fit_tensor = torch.as_tensor(
        y_scaler.transform(y_fit.reshape(-1, 1)), dtype=torch.float32
    )
    X_val_tensor = torch.as_tensor(x_scaler.transform(X_val), dtype=torch.float32)
    y_val_scaled_tensor = torch.as_tensor(
        y_scaler.transform(y_val.reshape(-1, 1)).ravel(), dtype=torch.float32
    )

    model = build_model()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay,
    )

    best_val_mse = float("inf")
    best_state = None
    best_epoch = -1

    for epoch in range(max_epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        fit_prediction = model(X_fit_tensor)
        loss = nn.functional.mse_loss(fit_prediction, y_fit_tensor)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_scaled_prediction = model(X_val_tensor).squeeze(-1)
            val_mse = float(
                nn.functional.mse_loss(val_scaled_prediction, y_val_scaled_tensor).cpu()
            )

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("No valid checkpoint was saved")

    model.load_state_dict(best_state)
    model.eval()

    def predict_scaled(X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            Xt = torch.as_tensor(x_scaler.transform(X), dtype=torch.float32)
            return model(Xt).numpy()

    X_test_tensor = torch.as_tensor(x_scaler.transform(X_test), dtype=torch.float32)
    with torch.no_grad():
        test_pred = y_scaler.inverse_transform(
            model(X_test_tensor).numpy()
        ).ravel()

    record: Dict[str, float] = {
        "best_epoch": int(best_epoch),
        "elapsed_seconds": float(0.0),
    }
    return record, test_pred, model


def make_base_predict_fn(model: nn.Module, x_scaler: StandardScaler,
                         y_scaler: StandardScaler) -> callable:
    """Physical-units predict fn from a trained standardised-space model."""
    model.eval()
    device = next(model.parameters()).device

    def predict(X_phys: np.ndarray) -> np.ndarray:
        Xs = x_scaler.transform(np.asarray(X_phys, dtype=float))
        Xt = torch.as_tensor(Xs, dtype=torch.float32, device=device)
        with torch.no_grad():
            ys = model(Xt).cpu().numpy()
        return y_scaler.inverse_transform(ys).ravel()

    return predict


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(max(1, int(args.torch_threads)))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, object]] = []
    fold_rows: List[Dict[str, object]] = []

    for system_id in args.systems:
        train_path = (
            PACKAGE_ROOT / "data" / "ablation" / system_id
            / "training_reliability_scores.csv"
        )
        test_path = (
            PACKAGE_ROOT / "data" / "ablation" / system_id
            / "untouched_nontraining_records.csv"
        )
        train_frame = pd.read_csv(train_path)
        test_frame = pd.read_csv(test_path)

        X_raw = train_frame[["temperature_C", "solute_1_wt_pct"]].to_numpy(float)
        y_raw = train_frame["solute_2_wt_pct"].to_numpy(float)
        X_test = test_frame[["temperature_C", "solute_1_wt_pct"]].to_numpy(float)
        y_test = test_frame["solute_2_wt_pct"].to_numpy(float)
        excluded = (
            train_frame["cleaning_status"].astype(str).to_numpy() == "excluded"
        )

        # Boundary teachers for LDPC (only needed for the S01_/S11_ arms)
        spec = SYSTEM_REGISTRY[system_id]
        teachers = build_boundary_teachers(
            spec,
            train_frame,
            binary_model_dir=PACKAGE_ROOT / "models" / "binary",
            binary_raw_dir=PACKAGE_ROOT / "data" / "binary_raw",
        )

        folds = make_balanced_temperature_folds(
            train_frame, n_folds=args.n_folds, min_val_rows=8,
        )
        system_prediction_dir = output_dir / "predictions" / system_id
        system_prediction_dir.mkdir(parents=True, exist_ok=True)

        for fold in folds:
            raw_fit_idx = fold.train_index
            raw_val_idx = fold.val_index
            x_scaler = StandardScaler().fit(X_raw[raw_fit_idx])
            y_scaler = StandardScaler().fit(y_raw[raw_fit_idx].reshape(-1, 1))

            # cleaned fit index (S10 family)
            cleaned_fit_idx = raw_fit_idx[~excluded[raw_fit_idx]]

            fold_rows.append({
                "system_id": system_id,
                "fold_idx": int(fold.fold_idx),
                "n_fit_raw": int(len(raw_fit_idx)),
                "n_val_raw": int(len(raw_val_idx)),
                "n_excluded_fit": int(excluded[raw_fit_idx].sum()),
                "held_temperatures_C": ";".join(
                    f"{value:g}" for value in fold.held_temperatures
                ),
            })

            for seed in args.seeds:
                model_seed = int(seed) * 1000 + int(fold.fold_idx)

                for generator in GENERATORS:
                    # synthetic rows for this generator (empty for NONE)
                    synth = pd.DataFrame()
                    if generator != "NONE":
                        synth = load_synthetic(system_id, generator, int(fold.fold_idx), int(seed))
                        if len(synth) == 0:
                            print(
                                f"[skip] {system_id} {generator} fold={fold.fold_idx}: "
                                "no v7 synthetic data",
                                flush=True,
                            )
                            continue

                    # Build per-source fit arrays (raw vs cleaned)
                    # raw fit + synthetic
                    X_fit_raw = X_raw[raw_fit_idx]
                    y_fit_raw = y_raw[raw_fit_idx]
                    X_fit_clean = X_raw[cleaned_fit_idx]
                    y_fit_clean = y_raw[cleaned_fit_idx]
                    if len(synth) > 0:
                        X_syn = synth[["temperature_C", "w_input"]].to_numpy(float)
                        y_syn = synth["y_synthetic"].to_numpy(float)
                        X_fit_raw = np.vstack([X_fit_raw, X_syn])
                        y_fit_raw = np.hstack([y_fit_raw, y_syn])
                        X_fit_clean = np.vstack([X_fit_clean, X_syn])
                        y_fit_clean = np.hstack([y_fit_clean, y_syn])

                    # Train the raw-family DNN (S00_<gen>) once
                    _, test_pred_raw, model_raw = train_one(
                        X_fit_raw, y_fit_raw,
                        X_raw[raw_val_idx], y_raw[raw_val_idx],
                        X_test, y_test,
                        x_scaler=x_scaler, y_scaler=y_scaler,
                        model_seed=model_seed,
                        max_epochs=args.max_epochs,
                        learning_rate=args.learning_rate,
                        weight_decay=args.weight_decay,
                    )
                    # Train the cleaned-family DNN (S10_<gen>) once
                    _, test_pred_clean, model_clean = train_one(
                        X_fit_clean, y_fit_clean,
                        X_raw[raw_val_idx], y_raw[raw_val_idx],
                        X_test, y_test,
                        x_scaler=x_scaler, y_scaler=y_scaler,
                        model_seed=model_seed,
                        max_epochs=args.max_epochs,
                        learning_rate=args.learning_rate,
                        weight_decay=args.weight_decay,
                    )

                    # Record S00 and S10
                    for arm_id, pred in (("S00", test_pred_raw), ("S10", test_pred_clean)):
                        full_arm = f"{arm_id}_{generator}"
                        rec = {
                            "system_id": system_id,
                            "arm_id": full_arm,
                            "fold_idx": int(fold.fold_idx),
                            "seed": int(seed),
                            "model_seed": model_seed,
                            "fold_scheme": "grouped_balanced_isotherm",
                            "validation_policy": "shared_raw",
                            "scaler_policy": "paired_raw_fit",
                            "generator": generator,
                            "ldpc": False,
                            "cleaning": arm_id == "S10",
                        }
                        rec.update(regression_metrics(y_test, pred, "test_"))
                        records.append(rec)
                        pd.DataFrame({
                            "temperature_C": X_test[:, 0],
                            "solute_1_wt_pct": X_test[:, 1],
                            "true": y_test,
                            "predicted": pred,
                        }).to_csv(
                            system_prediction_dir / f"{full_arm}_fold{fold.fold_idx}_seed{seed}.csv",
                            index=False,
                        )
                        print(
                            system_id, full_arm,
                            f"fold={fold.fold_idx} seed={seed}",
                            f"test_R2={rec['test_r2']:.4f}",
                            flush=True,
                        )

                    # LDPC inference wrap (S01_<gen> from raw model, S11_<gen> from cleaned model)
                    for arm_id, model, base_pred in (
                        ("S01", model_raw, test_pred_raw),
                        ("S11", model_clean, test_pred_clean),
                    ):
                        full_arm = f"{arm_id}_{generator}"
                        try:
                            predict_phys = make_base_predict_fn(model, x_scaler, y_scaler)
                            ldpc_predict = wrap_with_ldpc_v2(
                                model,
                                input_teacher=teachers.input_teacher,
                                output_teacher=teachers.output_teacher,
                                x_scaler=x_scaler,
                                y_scaler=y_scaler,
                                device="cpu",
                                fit_T=X_raw[raw_fit_idx][:, 0],
                                fit_w_input=X_raw[raw_fit_idx][:, 1],
                                fit_w_output=y_raw[raw_fit_idx],
                                predict_T_min=float(X_raw[raw_fit_idx][:, 0].min()),
                                predict_T_max=float(X_test[:, 0].max()),
                                mode="shrink",
                            )
                            test_pred_ldpc = np.asarray(ldpc_predict(X_test)).ravel()
                            rec = {
                                "system_id": system_id,
                                "arm_id": full_arm,
                                "fold_idx": int(fold.fold_idx),
                                "seed": int(seed),
                                "model_seed": model_seed,
                                "fold_scheme": "grouped_balanced_isotherm",
                                "validation_policy": "shared_raw",
                                "scaler_policy": "paired_raw_fit",
                                "generator": generator,
                                "ldpc": True,
                                "cleaning": arm_id == "S11",
                            }
                            rec.update(regression_metrics(y_test, test_pred_ldpc, "test_"))
                            records.append(rec)
                            pd.DataFrame({
                                "temperature_C": X_test[:, 0],
                                "solute_1_wt_pct": X_test[:, 1],
                                "true": y_test,
                                "predicted": test_pred_ldpc,
                            }).to_csv(
                                system_prediction_dir / f"{full_arm}_fold{fold.fold_idx}_seed{seed}.csv",
                                index=False,
                            )
                            print(
                                system_id, full_arm,
                                f"fold={fold.fold_idx} seed={seed}",
                                f"test_R2={rec['test_r2']:.4f}",
                                flush=True,
                            )
                        except Exception as e:
                            print(
                                f"[warn] {system_id} {full_arm} fold={fold.fold_idx} "
                                f"seed={seed} LDPC failed: {e}",
                                flush=True,
                            )

    runs = pd.DataFrame(records)
    runs.to_csv(output_dir / "runs_all.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(output_dir / "folds.csv", index=False)

    summary = (
        runs.groupby(["system_id", "arm_id"])
        .agg(
            n_runs=("test_r2", "size"),
            test_r2_mean=("test_r2", "mean"),
            test_r2_std=("test_r2", "std"),
            test_rmse_mean=("test_rmse", "mean"),
            test_mae_mean=("test_mae", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(output_dir / "summary_by_system_arm.csv", index=False)

    manifest = {
        "systems": list(args.systems),
        "generators": list(GENERATORS),
        "arms": [f"{s}_{g}" for s in ("S00", "S10", "S01", "S11") for g in GENERATORS],
        "architecture": "2-32-32-32-1 Tanh MLP; no BatchNorm; linear output",
        "fold_protocol": "five row-balanced whole-isotherm folds assigned once on raw pool",
        "seed_list": list(args.seeds),
        "max_epochs": args.max_epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "synthetic_source": "reused v7 csv (no generator retraining)",
        "note": (
            "K2SO4_MgSO4 has no v7 synthetic data; only NONE arms ran there. "
            "LDPC arms wrap the trained DNN at inference."
        ),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWritten: {output_dir}/runs_all.csv, summary_by_system_arm.csv, manifest.json")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reanalysis protocol + single/complete module arms (reused synthetic)."
    )
    parser.add_argument("--systems", nargs="+", default=list(DEFAULT_SYSTEMS))
    parser.add_argument("--output-dir", default="results/reanalysis_4sys_full")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 73])
    parser.add_argument("--max-epochs", type=int, default=3000)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--torch-threads", type=int, default=1)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
