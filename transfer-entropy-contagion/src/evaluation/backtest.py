"""
backtest.py
-----------
Phase 4: Evaluation & Ablation Study.

Trains two identically-configured LSTMs -- one with the Net Contagion
Signal feature, one without -- on the same chronological train/val/test
splits, and reports RMSE and directional F1-score on the held-out test
set. This isolates the marginal predictive value of the Transfer Entropy
signal from everything else (architecture, optimizer, data).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_squared_error

from src.models.lstm_predictor import TrainConfig, predict, train_model


@dataclass
class AblationResult:
    label: str
    rmse: float
    directional_f1: float
    n_obs: int


def directional_f1(y_true: pd.Series, y_pred: pd.Series) -> float:
    """
    F1-score of the *sign* of the forward return -- did the model call
    the up/down direction correctly? More informative than RMSE alone
    for a signal whose main claimed value is directional edge.
    """
    true_dir = (y_true > 0).astype(int)
    pred_dir = (y_pred > 0).astype(int)
    return float(f1_score(true_dir, pred_dir, zero_division=0))


def evaluate_predictions(y_true: pd.Series, y_pred: pd.Series, label: str) -> AblationResult:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return AblationResult(
        label=label,
        rmse=rmse,
        directional_f1=directional_f1(y_true, y_pred),
        n_obs=len(y_true),
    )


def run_ablation_study(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: TrainConfig,
) -> pd.DataFrame:
    """
    Trains + evaluates the "LSTM + Transfer Entropy" and "LSTM baseline"
    variants and returns a comparison table indexed by variant label.

    IMPORTANT: `train_df`, `val_df`, `test_df` must already contain the
    `net_contagion_signal` column (computed via
    `rolling_net_contagion_signal` in Phase 2) alongside `y_ret_1m`,
    `y_dvi`, and `y_fwd_return` from Phase 1. Splits must be chronological
    (no shuffling across the split boundaries) to avoid look-ahead bias.
    """
    results = []
    for use_te, label in [(True, "LSTM + Transfer Entropy"), (False, "LSTM baseline")]:
        model, _ = train_model(train_df, val_df, use_contagion_feature=use_te, cfg=cfg)
        y_pred, y_true = predict(
            model, test_df, use_contagion_feature=use_te, seq_len=cfg.seq_len, device=cfg.device
        )
        results.append(evaluate_predictions(y_true, y_pred, label))

    return pd.DataFrame([r.__dict__ for r in results]).set_index("label")
