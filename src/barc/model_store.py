# -*- coding: utf-8 -*-
"""Persist every fitted object so a run can be re-examined without refitting.

A results table records what a model scored. It does not record what the model
*was*, and once the process exits that is gone: the surface cannot be replotted
at a different resolution, a reviewer's "what does it predict at 150 C?" cannot
be answered, and a suspicious number cannot be traced to the weights that
produced it. Refitting is not a substitute - RMTS optimisation and WGAN training
are both seeded but neither is bit-reproducible across driver or library
versions, so a refit answers a slightly different question than the one that
generated the table.

Layout, one directory per ``(system, arm, fold, seed)`` unit::

    models/<system>__<arm>__fold<i>__seed<j>/
        manifest.json        what this unit was, and the metrics it produced
        dnn_selected.pt      best-validation-R2 state dict (DNN arms)
        dnn_last.pt          final-epoch state dict (DNN arms)
        scalers.pkl          fitted x/y StandardScalers
        history.csv          per-epoch loss and R2 trace
        synthetic.csv        the synthetic set actually used
        wgan_generator.pt    generator state dict and hyperparameters (arm A2)

and one directory per ``(system, fold)`` for the objects shared across arms::

    models/_shared/<system>__fold<i>/
        rmts_surface.pt      the fold's trend surface
        rmts_ensemble/       bootstrap members, when one was fitted
        fold_index.npz       train/val positional indices and held temperatures

Shared objects are written once and referenced by manifest, because an RMTS
surface is identical for every arm on a fold by construction; storing a copy per
unit would multiply the largest artifact by the number of arms for no
information gain.
"""
from __future__ import annotations

import json
import logging
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from barc import bootstrap  # noqa: F401  installs the vendor path
import pandas as pd

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"
SHARED_DIRNAME = "_shared"


# ==============================================================================
# Paths
# ==============================================================================

def unit_stem(system_id: str, arm_id: str, fold_idx: int, seed: int) -> str:
    """Canonical directory name for one unit."""
    return f"{system_id}__{arm_id}__fold{fold_idx}__seed{seed}"


def unit_dir(models_root: Path, system_id: str, arm_id: str, fold_idx: int, seed: int) -> Path:
    """Directory holding one unit's artifacts."""
    return Path(models_root) / unit_stem(system_id, arm_id, fold_idx, seed)


def shared_dir(models_root: Path, system_id: str, fold_idx: int) -> Path:
    """Directory holding the objects shared by every arm on one fold."""
    return Path(models_root) / SHARED_DIRNAME / f"{system_id}__fold{fold_idx}"


# ==============================================================================
# Saving
# ==============================================================================

def save_shared_fold_objects(
    models_root: Path,
    *,
    system_id: str,
    fold: Any,
    rmts_model: Optional[Any],
    rmts_ensemble: Optional[Any],
    overwrite: bool = False,
) -> Dict[str, str]:
    """Save the per-fold RMTS surface, ensemble and split indices.

    Idempotent: an existing complete directory is left alone unless
    ``overwrite`` is set, so the second arm on a fold costs nothing.

    Returns:
        Mapping of artifact name to path, relative to ``models_root``.
    """
    directory = shared_dir(models_root, system_id, fold.fold_idx)
    directory.mkdir(parents=True, exist_ok=True)
    written: Dict[str, str] = {}

    index_path = directory / "fold_index.npz"
    if overwrite or not index_path.exists():
        np.savez_compressed(
            index_path,
            train_index=np.asarray(fold.train_index),
            val_index=np.asarray(fold.val_index),
            held_temperatures=np.asarray(fold.held_temperatures, dtype=np.float64),
        )
    written["fold_index"] = str(index_path.relative_to(models_root))

    if rmts_model is not None:
        surface_path = directory / "rmts_surface.pt"
        if overwrite or not surface_path.exists():
            try:
                rmts_model.save(surface_path)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not save the RMTS surface for %s fold %d: %s",
                               system_id, fold.fold_idx, exc)
        if surface_path.exists():
            written["rmts_surface"] = str(surface_path.relative_to(models_root))

    if rmts_ensemble is not None:
        ensemble_dir = directory / "rmts_ensemble"
        if overwrite or not ensemble_dir.exists():
            ensemble_dir.mkdir(parents=True, exist_ok=True)
            for index, member in enumerate(rmts_ensemble.members):
                try:
                    member.save(ensemble_dir / f"member_{index:03d}.pt")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Could not save ensemble member %d: %s", index, exc)
            (ensemble_dir / "ensemble.json").write_text(
                json.dumps(
                    {
                        "n_members": len(rmts_ensemble.members),
                        "sigma_exp_wt_pct": float(rmts_ensemble.sigma_exp_wt_pct),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        if ensemble_dir.exists():
            written["rmts_ensemble"] = str(ensemble_dir.relative_to(models_root))

    return written


def save_unit(
    models_root: Path,
    *,
    system_id: str,
    arm: Any,
    fold_idx: int,
    seed: int,
    trained: Optional[Any],
    x_scaler: Any,
    y_scaler: Any,
    synthetic: Any,
    record: Dict[str, Any],
    shared: Dict[str, str],
    wgan_state: Optional[Dict[str, Any]] = None,
) -> str:
    """Save one unit's model and everything needed to reload it.

    Args:
        models_root: Root ``models`` directory of the run.
        system_id: System identifier.
        arm: The :class:`ArmSpec` executed.
        fold_idx: Fold index.
        seed: Seed.
        trained: The :class:`TrainedModel`, or ``None`` for predictor-free arms.
        x_scaler: Fitted input scaler.
        y_scaler: Fitted output scaler.
        synthetic: The :class:`SyntheticSet` used.
        record: The unit's metric record, embedded in the manifest.
        shared: Mapping returned by :func:`save_shared_fold_objects`.
        wgan_state: Optional generator state dict plus hyperparameters.

    Returns:
        The unit directory name.
    """
    import torch  # noqa: WPS433

    directory = unit_dir(models_root, system_id, arm.arm_id, fold_idx, seed)
    directory.mkdir(parents=True, exist_ok=True)
    artifacts: Dict[str, str] = {}

    if trained is not None:
        torch.save(trained.state_selected, directory / "dnn_selected.pt")
        torch.save(trained.state_last, directory / "dnn_last.pt")
        artifacts["dnn_selected"] = "dnn_selected.pt"
        artifacts["dnn_last"] = "dnn_last.pt"
        if trained.history:
            pd.DataFrame(trained.history).to_csv(directory / "history.csv", index=False)
            artifacts["history"] = "history.csv"

    with (directory / "scalers.pkl").open("wb") as handle:
        pickle.dump({"x_scaler": x_scaler, "y_scaler": y_scaler}, handle)
    artifacts["scalers"] = "scalers.pkl"

    if getattr(synthetic, "n", 0):
        pd.DataFrame(
            {
                "temperature_C": synthetic.X[:, 0],
                "w_input": synthetic.X[:, 1],
                "y_synthetic": synthetic.y,
            }
        ).to_csv(directory / "synthetic.csv", index=False)
        artifacts["synthetic"] = "synthetic.csv"

    if wgan_state is not None:
        torch.save(wgan_state, directory / "wgan_generator.pt")
        artifacts["wgan_generator"] = "wgan_generator.pt"

    manifest = {
        "system_id": system_id,
        "arm": asdict(arm) if hasattr(arm, "__dataclass_fields__") else str(arm),
        "fold_idx": int(fold_idx),
        "seed": int(seed),
        "architecture": {
            "in_dim": 2,
            "out_dim": 1,
            "layer_dim": int(record.get("dnn_layer_dim", 3)),
            "node_dim": int(record.get("dnn_node_dim", 32)),
        },
        "artifacts": artifacts,
        "shared_artifacts": shared,
        "record": {
            key: value
            for key, value in record.items()
            if not isinstance(value, (np.ndarray, pd.DataFrame))
        },
    }
    (directory / MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return directory.name


# ==============================================================================
# Loading
# ==============================================================================

def list_saved_units(models_root: Path) -> pd.DataFrame:
    """Index every saved unit under ``models_root``."""
    root = Path(models_root)
    if not root.exists():
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    for manifest_path in sorted(root.glob(f"*/{MANIFEST_NAME}")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows.append(
            {
                "system_id": manifest["system_id"],
                "arm_id": manifest["arm"]["arm_id"] if isinstance(manifest["arm"], dict)
                else manifest["arm"],
                "fold_idx": manifest["fold_idx"],
                "seed": manifest["seed"],
                "directory": str(manifest_path.parent),
                "has_dnn": "dnn_selected" in manifest["artifacts"],
            }
        )
    return pd.DataFrame(rows)


def load_unit(
    directory: Path,
    *,
    checkpoint: str = "selected",
    device: str = "auto",
) -> Dict[str, Any]:
    """Reload one saved unit into a callable predictor.

    Args:
        directory: The unit directory written by :func:`save_unit`.
        checkpoint: ``'selected'`` or ``'last'``.
        device: ``'auto'``, ``'cuda'`` or ``'cpu'``.

    Returns:
        Dict with ``manifest``, ``model``, ``x_scaler``, ``y_scaler``,
        ``device`` and ``predict``, where ``predict(X)`` maps physical
        ``[T, w_input]`` rows to physical ``w_output``.

    Raises:
        FileNotFoundError: If the directory holds no manifest.
        ValueError: If ``checkpoint`` is unknown or the unit saved no network.
    """
    directory = Path(directory)
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest at {manifest_path}")
    if checkpoint not in ("selected", "last"):
        raise ValueError(f"checkpoint must be 'selected' or 'last', got '{checkpoint}'")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    artifact_key = f"dnn_{checkpoint}"
    if artifact_key not in manifest["artifacts"]:
        raise ValueError(
            f"{directory.name} saved no '{checkpoint}' network. Predictor-free arms "
            "store only the shared RMTS surface; load that instead."
        )

    # Imported after validation so a predictor-free unit reports the real reason
    # rather than an ImportError from a stack it never needed.
    import torch  # noqa: WPS433

    from barc.dnn_trainer import predict_with_scalers, resolve_device

    with (directory / manifest["artifacts"]["scalers"]).open("rb") as handle:
        scalers = pickle.load(handle)

    resolved = resolve_device(device)
    architecture = manifest["architecture"]

    from utils_solubility import DNN  # noqa: WPS433

    model = DNN(
        in_dim=architecture["in_dim"],
        out_dim=architecture["out_dim"],
        layer_dim=architecture["layer_dim"],
        node_dim=architecture["node_dim"],
    ).to(resolved)
    state = torch.load(directory / manifest["artifacts"][artifact_key],
                       map_location=resolved)
    model.load_state_dict(state)
    model.eval()

    def predict(X: np.ndarray) -> np.ndarray:
        return predict_with_scalers(
            model, scalers["x_scaler"], scalers["y_scaler"], X, str(resolved)
        )

    return {
        "manifest": manifest,
        "model": model,
        "x_scaler": scalers["x_scaler"],
        "y_scaler": scalers["y_scaler"],
        "device": str(resolved),
        "predict": predict,
    }

