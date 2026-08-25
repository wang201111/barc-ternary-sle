# -*- coding: utf-8 -*-
"""DNN trainer using a fully connected Tanh MLP.

Architecture:
    Input(2) -> [Linear(32) -> Tanh] × 3 -> Linear(1)

The model does not use BatchNorm, dropout, or an output activation.
The selected checkpoint minimizes validation MSE in standardized output space,
with early stopping based on patience.

**Two reported checkpoints.** ``selected`` is the best-validation-MSE
checkpoint (with early stopping). ``last`` is the final epoch.
Checkpoint selection on a small grouped validation set is itself a source of
optimism, and an ablation whose conclusion flips between the two is not a
result worth putting in a paper. Reporting both makes that visible.

There are no per-sample weights. Real rows and synthetic rows enter one plain
MSE at equal footing, so a generator's influence on the fit is set by how many
points it contributes and by nothing else.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from barc import bootstrap  # noqa: F401  installs the vendor path

logger = logging.getLogger(__name__)


# ==============================================================================
# Configuration
# ==============================================================================

@dataclass
class TrainerConfig:
    """DNN training configuration.

    Architecture: 3 hidden layers of 32 nodes each, Tanh activation, no BatchNorm.
    Training: Adam with lr=1e-4, weight decay 1e-4, up to 3000 epochs with early stopping.
    Checkpoint: Minimum validation MSE (in standardized space) with patience=150.

    Attributes:
        epochs: Maximum training epochs.
        learning_rate: Adam learning rate.
        layer_dim: Number of linear layers including output layer.
                    4 means: 3 hidden layers + 1 output layer.
        node_dim: Hidden layer width.
        weight_decay: Adam L2 regularization strength.
        batch_size: Mini-batch size. Only consulted when ``full_batch`` is off.
        full_batch: Use one batch of exactly ``len(X_real) + len(X_syn)``. This
            keeps "one optimiser step per epoch" true for every arm.
        min_epochs: Minimum epochs before early stopping can trigger.
        patience: Early stopping patience (epochs without improvement).
        min_delta: Minimum MSE improvement to reset patience counter.
        restore_best_weights: Load best checkpoint at end (always True for this trainer).
        scaler_fit_on: ``'real'`` fits the input/output standardisation on the
            real rows only and transforms the synthetic rows with it;
            ``'all'`` reproduces the original behaviour of fitting on the union.
        device: ``'auto'``, ``'cuda'`` or ``'cpu'``.
        require_gpu: Fail rather than silently run on CPU.
        seed: Random seed.
    """

    epochs: int = 3000
    learning_rate: float = 1e-4
    layer_dim: int = 4  # 3 hidden layers + 1 output layer
    node_dim: int = 32
    weight_decay: float = 1e-4
    batch_size: int = 2000
    full_batch: bool = True
    min_epochs: int = 100
    patience: int = 150
    min_delta: float = 1e-5
    restore_best_weights: bool = True
    scaler_fit_on: str = "real"
    device: str = "auto"
    require_gpu: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        if self.scaler_fit_on not in ("real", "all"):
            raise ValueError(
                f"scaler_fit_on must be 'real' or 'all', got '{self.scaler_fit_on}'"
            )


@dataclass
class TrainedModel:
    """Everything downstream stages need from one training run.

    Attributes:
        model: The network, loaded with the ``selected`` checkpoint.
        state_selected: Minimum-validation-MSE checkpoint weights.
        state_last: Final-epoch weights.
        x_scaler: Fitted input scaler.
        y_scaler: Fitted output scaler.
        device: Device string actually used.
        best_epoch: Epoch of the selected checkpoint.
        best_val_r2: Validation R-squared at that epoch.
        history: Per-epoch training trace.
        synthetic_share: Real/synthetic row bookkeeping.
    """

    model: Any
    state_selected: Dict[str, Any]
    state_last: Dict[str, Any]
    x_scaler: Any
    y_scaler: Any
    device: str
    best_epoch: int
    best_val_r2: float
    best_val_mse: float
    stopped_epoch: int
    early_stopped: bool
    history: Dict[str, List[float]] = field(default_factory=dict)
    synthetic_share: Dict[str, float] = field(default_factory=dict)

    def load_checkpoint(self, which: str) -> Any:
        """Load ``'selected'`` or ``'last'`` weights into the model in place."""
        if which not in ("selected", "last"):
            raise ValueError(f"which must be 'selected' or 'last', got '{which}'")
        state = self.state_selected if which == "selected" else self.state_last
        self.model.load_state_dict(state)
        self.model.eval()
        return self.model


# ==============================================================================
# Helpers
# ==============================================================================

def resolve_device(requested: str, *, require_gpu: bool = False) -> Any:
    """Resolve the compute device, refusing to downgrade silently.

    Raises:
        RuntimeError: If a GPU is required or explicitly requested but CUDA is
            unavailable.
    """
    import torch  # noqa: WPS433

    available = torch.cuda.is_available()
    if require_gpu and not available:
        raise RuntimeError("GPU execution was required but CUDA is not available")
    if requested == "cuda" and not available:
        raise RuntimeError("device='cuda' was requested but CUDA is not available")
    if requested == "auto":
        return torch.device("cuda" if available else "cpu")
    return torch.device(requested)


def describe_synthetic_share(n_real: int, n_synthetic: int) -> Dict[str, float]:
    """How much of the training set each source supplied.

    With no weights in the loss, the share of rows *is* the share of the
    objective, so this three-number summary is the whole story - there is no
    longer a gap between "how many points" and "how loud they are" for a
    bookkeeping function to close.
    """
    total = int(n_real) + int(n_synthetic)
    return {
        "n_real": float(n_real),
        "n_synthetic": float(n_synthetic),
        "synthetic_fraction": float(n_synthetic / total) if total > 0 else 0.0,
    }


# ==============================================================================
# Training
# ==============================================================================

def train_dnn(
    X_real: np.ndarray,
    y_real: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    X_syn: Optional[np.ndarray] = None,
    y_syn: Optional[np.ndarray] = None,
    config: Optional[TrainerConfig] = None,
    verbose: bool = False,
    x_scaler: Optional[Any] = None,
    y_scaler: Optional[Any] = None,
) -> TrainedModel:
    """Train the ternary DNN on real rows plus any synthetic rows.

    Args:
        X_real: Real fitting rows ``[n, 2]``.
        y_real: Real fitting labels ``[n]``.
        X_val: Grouped-by-temperature validation rows.
        y_val: Validation labels.
        X_syn: Optional synthetic rows.
        y_syn: Optional synthetic labels.
        config: Training configuration.
        verbose: Log a progress line every 100 epochs.
        x_scaler: Optional pre-fitted input scaler (for paired-scaler mode).
        y_scaler: Optional pre-fitted output scaler (for paired-scaler mode).

    Returns:
        A :class:`TrainedModel`.

    Raises:
        ValueError: On shape inconsistencies.
        RuntimeError: If the loss becomes non-finite.
    """
    import torch  # noqa: WPS433
    import torch.nn as nn  # noqa: WPS433
    from sklearn.metrics import r2_score  # noqa: WPS433
    from sklearn.preprocessing import StandardScaler  # noqa: WPS433
    from torch.utils.data import DataLoader, TensorDataset  # noqa: WPS433
    from utils_solubility import DNN  # noqa: WPS433

    config = config or TrainerConfig()

    X_real = np.asarray(X_real, dtype=np.float64).reshape(-1, 2)
    y_real = np.asarray(y_real, dtype=np.float64).reshape(-1)
    if len(X_real) != len(y_real):
        raise ValueError("Real features and labels disagree in length")

    if X_syn is None or len(X_syn) == 0:
        X_syn = np.zeros((0, 2))
        y_syn = np.zeros(0)
    else:
        X_syn = np.asarray(X_syn, dtype=np.float64).reshape(-1, 2)
        y_syn = np.asarray(y_syn, dtype=np.float64).reshape(-1)
        if len(X_syn) != len(y_syn):
            raise ValueError("Synthetic features and labels disagree in length")

    X_all = np.vstack([X_real, X_syn])
    y_all = np.concatenate([y_real, y_syn])
    if len(X_all) == 0:
        raise ValueError("Nothing to train on: no real and no synthetic rows")

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = resolve_device(config.device, require_gpu=config.require_gpu)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    # The standardisation is fitted on the real rows only by default: it is a
    # property of the measured data, not of how many points an augmenter chose
    # to add. Fitting it on the union makes the coordinate system arm-dependent
    # and confounds every augmented-versus-unaugmented comparison.
    #
    # If external scalers are provided (paired-scaler mode), use them directly.
    if x_scaler is not None and y_scaler is not None:
        # Paired-scaler mode: use pre-fitted scalers
        pass
    elif config.scaler_fit_on == "real":
        x_scaler = StandardScaler().fit(X_real)
        y_scaler = StandardScaler().fit(y_real.reshape(-1, 1))
    else:
        x_scaler = StandardScaler().fit(X_all)
        y_scaler = StandardScaler().fit(y_all.reshape(-1, 1))

    X_all_scaled = x_scaler.transform(X_all)
    y_all_scaled = y_scaler.transform(y_all.reshape(-1, 1)).ravel()
    X_val_scaled = x_scaler.transform(np.asarray(X_val, dtype=np.float64).reshape(-1, 2))
    y_val = np.asarray(y_val, dtype=np.float64).reshape(-1)

    # One batch per epoch on every arm. With a fixed batch size the augmented
    # arms take twice as many optimiser steps for the same epoch budget, which
    # is a training-length difference wearing an augmentation label.
    batch_size = len(X_all_scaled) if config.full_batch else int(config.batch_size)
    steps_per_epoch = int(np.ceil(len(X_all_scaled) / max(batch_size, 1)))
    if steps_per_epoch != 1:
        logger.warning(
            "Training runs %d optimiser steps per epoch (n=%d, batch_size=%d). "
            "Arms with different sample counts will not be comparable at a fixed "
            "epoch budget.",
            steps_per_epoch,
            len(X_all_scaled),
            batch_size,
        )

    generator = torch.Generator()
    generator.manual_seed(config.seed)
    loader = DataLoader(
        TensorDataset(
            torch.FloatTensor(X_all_scaled),
            torch.FloatTensor(y_all_scaled),
        ),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    model = DNN(
        in_dim=X_all.shape[1],
        out_dim=1,
        layer_dim=config.layer_dim,
        node_dim=config.node_dim,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=float(config.weight_decay),
    )

    X_val_tensor = torch.FloatTensor(X_val_scaled).to(device)
    X_all_tensor = torch.FloatTensor(X_all_scaled).to(device)

    # Validation target in scaled space for MSE checkpoint selection
    y_val_scaled = y_scaler.transform(y_val.reshape(-1, 1)).ravel()
    y_val_scaled_tensor = torch.FloatTensor(y_val_scaled).to(device)

    n_real = int(len(X_real))
    history: Dict[str, List[float]] = {
        "mse": [],
        "train_r2": [],
        "train_r2_real": [],
        "val_r2": [],
        "val_mse": [],
    }

    # Checkpoint selection based on validation MSE
    best_val_mse = float("inf")
    best_val_r2 = -float("inf")
    best_epoch = -1
    state_selected: Optional[Dict[str, Any]] = None
    epochs_without_improvement = 0
    early_stopped = False
    stopped_epoch = config.epochs - 1

    # Self-check: assertions always run; verbose controls logging only.
    n_linear = sum(isinstance(m, nn.Linear) for m in model.modules())
    n_tanh = sum(isinstance(m, nn.Tanh) for m in model.modules())
    n_bn = sum(isinstance(m, nn.BatchNorm1d) for m in model.modules())
    n_prelu = sum(
        isinstance(m, (nn.PReLU, nn.ReLU, nn.LeakyReLU))
        for m in model.modules()
    )
    assert n_linear == config.layer_dim, (
        f"Expected {config.layer_dim} Linear layers, got {n_linear}"
    )
    assert n_tanh == config.layer_dim - 1, (
        f"Expected {config.layer_dim - 1} Tanh activations, got {n_tanh}"
    )
    assert n_bn == 0, f"Expected 0 BatchNorm layers, got {n_bn}"
    assert n_prelu == 0, f"Expected 0 PReLU/ReLU layers, got {n_prelu}"
    if verbose:
        logger.info("DNN architecture check:")
        logger.info(str(model))
        logger.info(
            "Linear layers: %d, Tanh: %d, BatchNorm: %d, PReLU/ReLU: %d",
            n_linear, n_tanh, n_bn, n_prelu,
        )

    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_rows = 0
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            prediction = model(X_batch).squeeze(-1)
            loss = nn.functional.mse_loss(prediction, y_batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"MSE became non-finite at epoch {epoch}")
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.detach().cpu()) * int(len(X_batch))
            epoch_rows += int(len(X_batch))

        model.eval()
        with torch.no_grad():
            # Validation MSE in scaled space
            val_pred_scaled_tensor = model(X_val_tensor).squeeze(-1)
            val_mse = nn.functional.mse_loss(
                val_pred_scaled_tensor,
                y_val_scaled_tensor,
            ).item()

            # Metrics in physical space for logging
            train_pred = y_scaler.inverse_transform(
                model(X_all_tensor).cpu().numpy()
            ).ravel()
            val_pred = y_scaler.inverse_transform(
                val_pred_scaled_tensor.cpu().numpy().reshape(-1, 1)
            ).ravel()

        train_r2 = float(r2_score(y_all, train_pred))
        # ``train_r2`` is computed against ``y_all``, which on an augmented arm
        # is partly the augmenter's own labels; a high value there can mean the
        # network fitted the teacher surface. ``train_r2_real`` is the same
        # quantity restricted to measured rows and is the one to read.
        train_r2_real = float(r2_score(y_real, train_pred[:n_real]))
        val_r2 = float(r2_score(y_val, val_pred))

        history["mse"].append(epoch_loss / max(epoch_rows, 1))
        history["train_r2"].append(train_r2)
        history["train_r2_real"].append(train_r2_real)
        history["val_r2"].append(val_r2)
        history["val_mse"].append(val_mse)

        # Checkpoint selection: minimum validation MSE
        if val_mse < best_val_mse - config.min_delta:
            best_val_mse = val_mse
            best_val_r2 = val_r2
            best_epoch = epoch
            state_selected = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # Early stopping
        if (
            epoch + 1 >= config.min_epochs
            and epochs_without_improvement >= config.patience
        ):
            early_stopped = True
            stopped_epoch = epoch
            if verbose:
                logger.info(
                    "Early stopping at epoch %d (best epoch %d, val MSE %.6f)",
                    epoch,
                    best_epoch,
                    best_val_mse,
                )
            break

        if verbose and (epoch % 100 == 0 or epoch == config.epochs - 1):
            logger.info(
                "epoch %4d | train MSE %.6f | val MSE %.6f | train R2 %.4f | val R2 %.4f",
                epoch,
                history["mse"][-1],
                val_mse,
                train_r2,
                val_r2,
            )

    state_last = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    if state_selected is None:
        logger.warning(
            "No checkpoint was saved (this should not happen). "
            "Using final epoch for both checkpoints."
        )
        state_selected = {k: v.clone() for k, v in state_last.items()}
        best_epoch = stopped_epoch
        best_val_r2 = history["val_r2"][-1]
        best_val_mse = history["val_mse"][-1]

    # Restore best weights
    if config.restore_best_weights:
        model.load_state_dict(state_selected)
        model.eval()

    if verbose:
        logger.info(
            "Training finished: stopped at epoch %d, best checkpoint at epoch %d (val MSE %.6f, val R2 %.4f)",
            stopped_epoch,
            best_epoch,
            best_val_mse,
            best_val_r2,
        )

    return TrainedModel(
        model=model,
        state_selected=state_selected,
        state_last=state_last,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        device=str(device),
        best_epoch=int(best_epoch),
        best_val_r2=float(best_val_r2),
        best_val_mse=float(best_val_mse),
        stopped_epoch=int(stopped_epoch),
        early_stopped=bool(early_stopped),
        history=history,
        synthetic_share={
            **describe_synthetic_share(len(X_real), len(X_syn)),
            "steps_per_epoch": float(steps_per_epoch),
            "batch_size_used": float(batch_size),
            "scaler_fit_on_real": float(config.scaler_fit_on == "real"),
            "early_stopped": float(early_stopped),
            "stopped_epoch": float(stopped_epoch),
            "best_val_mse": float(best_val_mse),
        },
    )


def predict_with_scalers(
    model: Any,
    x_scaler: Any,
    y_scaler: Any,
    X: np.ndarray,
    device: str,
) -> np.ndarray:
    """Predict physical ``w_output`` for physical ``[T, w_input]`` rows."""
    import torch  # noqa: WPS433

    model.eval()
    X = np.asarray(X, dtype=np.float64).reshape(-1, 2)
    with torch.no_grad():
        tensor = torch.FloatTensor(x_scaler.transform(X)).to(device)
        scaled = model(tensor).cpu().numpy()
    return y_scaler.inverse_transform(scaled).ravel()
