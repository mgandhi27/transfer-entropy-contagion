"""
run_pipeline.py
---------------
End-to-end orchestration: Phase 1 (data) -> Phase 2 (TE) -> Phase 3 (LSTM)
-> Phase 4 (ablation evaluation).

Usage:
    python scripts/run_pipeline.py --config config.yaml

Expects config['data']['source_csv'] / ['target_csv'] to point at 1-minute
OHLCV CSVs (see src/data_engineering/ingest.py for the expected schema).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_engineering.ingest import (
    build_feature_frame,
    load_ohlcv_csv,
    restrict_to_regular_session,
)
from src.entropy.ksg_transfer_entropy import rolling_net_contagion_signal
from src.evaluation.backtest import run_ablation_study
from src.models.lstm_predictor import TrainConfig


def chronological_split(df: pd.DataFrame, train_frac: float, val_frac: float):
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train : n_train + n_val]
    test_df = df.iloc[n_train + n_val :]
    return train_df, val_df, test_df


def main(config_path: str) -> None:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # ---------------- Phase 1: Data Engineering ----------------
    print("[Phase 1] Loading OHLCV data and computing DVI ...")
    df_x = load_ohlcv_csv(cfg["data"]["source_csv"])
    df_y = load_ohlcv_csv(cfg["data"]["target_csv"])

    if cfg["data"].get("regular_session_only", True):
        df_x = restrict_to_regular_session(
            df_x, cfg["data"]["session_start"], cfg["data"]["session_end"]
        )
        df_y = restrict_to_regular_session(
            df_y, cfg["data"]["session_start"], cfg["data"]["session_end"]
        )

    features = build_feature_frame(
        df_x,
        df_y,
        dvi_window=cfg["dvi"]["window"],
        forward_return_horizon=cfg["target"]["forward_return_horizon"],
    )
    print(f"  -> aligned feature frame: {features.shape}")

    # ---------------- Phase 2: Transfer Entropy Engine ----------------
    print("[Phase 2] Estimating rolling Net Contagion Signal (KSG Transfer Entropy) ...")
    te_cfg = cfg["transfer_entropy"]
    net_signal = rolling_net_contagion_signal(
        x=features["x_dvi"],
        y=features["y_dvi"],
        window=te_cfg["rolling_window"],
        step=te_cfg["rolling_step"],
        k=te_cfg["k"],
        source_embed_dim=te_cfg["source_embed_dim"],
        target_embed_dim=te_cfg["target_embed_dim"],
        embed_lag=te_cfg["embed_lag"],
        horizon=te_cfg["horizon"],
        noise_std=te_cfg["noise_std"],
        random_state=te_cfg["random_state"],
    )
    features = features.join(net_signal["Net_Contagion_Signal"].rename("net_contagion_signal"))
    features = features.dropna(subset=["net_contagion_signal", "y_fwd_return"])
    print(f"  -> feature frame with TE signal: {features.shape}")

    # ---------------- Phase 3 / 4: LSTM + Ablation Study ----------------
    print("[Phase 3/4] Training LSTM variants and running ablation study ...")
    splits = cfg["splits"]
    train_df, val_df, test_df = chronological_split(
        features, splits["train_frac"], splits["val_frac"]
    )

    lstm_cfg = cfg["lstm"]
    train_config = TrainConfig(
        seq_len=lstm_cfg["seq_len"],
        hidden_size=lstm_cfg["hidden_size"],
        num_layers=lstm_cfg["num_layers"],
        dropout=lstm_cfg["dropout"],
        lr=lstm_cfg["lr"],
        weight_decay=lstm_cfg["weight_decay"],
        batch_size=lstm_cfg["batch_size"],
        epochs=lstm_cfg["epochs"],
        patience=lstm_cfg["patience"],
    )

    results = run_ablation_study(train_df, val_df, test_df, train_config)

    print("\n=== Ablation Study Results (held-out test set) ===")
    print(results.to_string())

    out_path = Path("data/processed/ablation_results.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_path)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()
    main(args.config)
