"""
lstm_predictor.py
-----------------
Phase 3: The LSTM Predictive Layer.

A PyTorch sequence model that predicts Asset Y's forward return using:
    - y_ret_1m : Y's own recent 1-minute log returns
    - y_dvi    : Y's own Directional Volume Imbalance (order-flow proxy)
    - net_contagion_signal : TE_X->Y - TE_Y->X from Phase 2

`use_contagion_feature=False` drops the third feature, giving the
baseline architecture used in the Phase 4 ablation study -- same model
capacity, same training procedure, the only difference is whether the
TE signal is visible to the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

FULL_FEATURE_COLUMNS = ["y_ret_1m", "y_dvi", "net_contagion_signal"]
BASELINE_FEATURE_COLUMNS = ["y_ret_1m", "y_dvi"]
TARGET_COLUMN = "y_fwd_return"


class SequenceWindowDataset(Dataset):
    """
    Converts a feature DataFrame into overlapping sequences for many-to-one
    LSTM regression:

        X_i = features[i : i + seq_len]
        y_i = target[i + seq_len]   (i.e. the target aligned to the bar
                                      immediately following the window)
    """

    def __init__(self, df: pd.DataFrame, feature_cols: List[str], target_col: str, seq_len: int):
        data = df[feature_cols + [target_col]].dropna()
        if len(data) <= seq_len:
            raise ValueError(
                f"Not enough rows ({len(data)}) to build a single sequence of length {seq_len}"
            )

        features = data[feature_cols].to_numpy(dtype=np.float32)
        targets = data[target_col].to_numpy(dtype=np.float32)

        n = len(data)
        self.X = np.stack([features[i - seq_len : i] for i in range(seq_len, n)])
        self.y = targets[seq_len:n]
        self.index = data.index[seq_len:n]
        self.feature_cols = feature_cols

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return torch.from_numpy(self.X[i]), torch.tensor(self.y[i])


class ContagionLSTM(nn.Module):
    """
    Stacked LSTM -> LayerNorm -> MLP head, many-to-one regression.
    Sized deliberately small (default hidden_size=64) since the feature
    set here is 2-3 dimensional; the bottleneck should be the signal
    quality, not model capacity, which keeps the ablation study
    (Phase 4) a fair comparison of *features*, not of network size.
    """

    def __init__(self, n_features: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)          # out: (batch, seq_len, hidden_size)
        last_hidden = out[:, -1, :]    # many-to-one: take final timestep
        return self.head(last_hidden).squeeze(-1)


@dataclass
class TrainConfig:
    seq_len: int = 30
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 128
    epochs: int = 50
    patience: int = 8
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def build_model(n_features: int, cfg: TrainConfig) -> ContagionLSTM:
    return ContagionLSTM(n_features, cfg.hidden_size, cfg.num_layers, cfg.dropout).to(cfg.device)


def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    use_contagion_feature: bool,
    cfg: TrainConfig,
) -> Tuple[ContagionLSTM, dict]:
    """
    Trains one model to convergence (or until `cfg.patience` epochs
    without validation improvement) and returns the best-validation-loss
    checkpoint plus a loss history dict.
    """
    feature_cols = FULL_FEATURE_COLUMNS if use_contagion_feature else BASELINE_FEATURE_COLUMNS

    train_ds = SequenceWindowDataset(train_df, feature_cols, TARGET_COLUMN, cfg.seq_len)
    val_ds = SequenceWindowDataset(val_df, feature_cols, TARGET_COLUMN, cfg.seq_len)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = build_model(len(feature_cols), cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    for _ in range(cfg.epochs):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(cfg.device), yb.to(cfg.device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += loss.item() * len(yb)
        train_loss = running / len(train_ds)

        model.eval()
        val_running = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(cfg.device), yb.to(cfg.device)
                val_running += loss_fn(model(xb), yb).item() * len(yb)
        val_loss = val_running / len(val_ds)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss - 1e-8:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


@torch.no_grad()
def predict(
    model: ContagionLSTM,
    df: pd.DataFrame,
    use_contagion_feature: bool,
    seq_len: int,
    device: str,
) -> Tuple[pd.Series, pd.Series]:
    """Returns (y_pred, y_true) as aligned pandas Series indexed by timestamp."""
    feature_cols = FULL_FEATURE_COLUMNS if use_contagion_feature else BASELINE_FEATURE_COLUMNS
    ds = SequenceWindowDataset(df, feature_cols, TARGET_COLUMN, seq_len)
    loader = DataLoader(ds, batch_size=256, shuffle=False)

    model.eval()
    preds = []
    for xb, _ in loader:
        preds.append(model(xb.to(device)).cpu().numpy())
    preds = np.concatenate(preds)

    return (
        pd.Series(preds, index=ds.index, name="y_pred"),
        pd.Series(ds.y, index=ds.index, name="y_true"),
    )
