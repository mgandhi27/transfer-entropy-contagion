"""
generate_report_plots.py
-------------------------
Runs Phases 1->4 (same as run_pipeline.py) and additionally saves the two
plots you'd want in a README or portfolio writeup:

    results/net_contagion_signal.png   -- price action + TE signal over time
    results/ablation_comparison.png    -- RMSE / F1, baseline vs. TE-augmented LSTM

Usage:
    python scripts/generate_report_plots.py --config config.yaml

    # or, before you have real data wired up, see what the plots look
    # like on a synthetic coupled series:
    python scripts/generate_report_plots.py --synthetic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_engineering.ingest import build_feature_frame, load_ohlcv_csv, restrict_to_regular_session
from src.entropy.ksg_transfer_entropy import rolling_net_contagion_signal
from src.evaluation.backtest import run_ablation_study
from src.evaluation.plotting import plot_ablation_comparison, plot_net_contagion_signal
from src.models.lstm_predictor import TrainConfig


def chronological_split(df: pd.DataFrame, train_frac: float, val_frac: float):
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return df.iloc[:n_train], df.iloc[n_train : n_train + n_val], df.iloc[n_train + n_val :]


def build_synthetic_features(n: int = 2500, seed: int = 5) -> pd.DataFrame:
    """
    A synthetic-but-plausible feature frame (X truly drives Y) so you can
    see exactly what both plots look like before real data is wired up.
    Mimics the shape of what build_feature_frame() + the TE step produce.
    """
    rng = np.random.default_rng(seed)
    x_dvi = np.zeros(n)
    y_dvi = np.zeros(n)
    for t in range(1, n):
        x_dvi[t] = 0.5 * x_dvi[t - 1] + rng.normal(scale=1.0)
        y_dvi[t] = 0.5 * y_dvi[t - 1] + 0.65 * x_dvi[t - 1] + rng.normal(scale=1.0)
    x_dvi = np.tanh(x_dvi * 0.3)
    y_dvi = np.tanh(y_dvi * 0.3)

    idx = pd.date_range("2026-01-02 09:30", periods=n, freq="1min")
    x_close = 500 + np.cumsum(x_dvi * 0.05 + rng.normal(0, 0.03, n))
    y_close = 430 + np.cumsum(y_dvi * 0.05 + rng.normal(0, 0.03, n))

    df = pd.DataFrame(
        {
            "x_close": x_close,
            "x_dvi": x_dvi,
            "x_ret_1m": np.diff(x_close, prepend=x_close[0]),
            "y_close": y_close,
            "y_dvi": y_dvi,
            "y_ret_1m": np.diff(y_close, prepend=y_close[0]),
        },
        index=idx,
    )
    df["y_fwd_return"] = np.log(pd.Series(y_close, index=idx).shift(-5) / pd.Series(y_close, index=idx))
    return df


def run(config_path: str = None, synthetic: bool = False) -> None:
    if synthetic:
        print("[synthetic mode] building a synthetic coupled dataset ...")
        features = build_synthetic_features()
        te_cfg = dict(k=4, source_embed_dim=1, target_embed_dim=1, embed_lag=1,
                      horizon=5, rolling_window=200, rolling_step=5,
                      noise_std=1e-10, random_state=42)
        lstm_cfg = dict(seq_len=30, hidden_size=32, num_layers=1, dropout=0.2,
                         lr=1e-3, weight_decay=1e-5, batch_size=64, epochs=8, patience=4)
        splits = dict(train_frac=0.6, val_frac=0.2)
    else:
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        print("[Phase 1] Loading OHLCV data and computing DVI ...")
        df_x = load_ohlcv_csv(cfg["data"]["source_csv"])
        df_y = load_ohlcv_csv(cfg["data"]["target_csv"])
        if cfg["data"].get("regular_session_only", True):
            df_x = restrict_to_regular_session(df_x, cfg["data"]["session_start"], cfg["data"]["session_end"])
            df_y = restrict_to_regular_session(df_y, cfg["data"]["session_start"], cfg["data"]["session_end"])
        features = build_feature_frame(
            df_x, df_y,
            dvi_window=cfg["dvi"]["window"],
            forward_return_horizon=cfg["target"]["forward_return_horizon"],
        )
        te_cfg = cfg["transfer_entropy"]
        lstm_cfg = cfg["lstm"]
        splits = cfg["splits"]

    print("[Phase 2] Estimating rolling Net Contagion Signal ...")
    net_signal = rolling_net_contagion_signal(
        x=features["x_dvi"], y=features["y_dvi"],
        window=te_cfg["rolling_window"], step=te_cfg["rolling_step"], k=te_cfg["k"],
        source_embed_dim=te_cfg["source_embed_dim"], target_embed_dim=te_cfg["target_embed_dim"],
        embed_lag=te_cfg["embed_lag"], horizon=te_cfg["horizon"],
        noise_std=te_cfg["noise_std"], random_state=te_cfg["random_state"],
    )
    features = features.join(net_signal)
    features = features.rename(columns={"Net_Contagion_Signal": "net_contagion_signal"})
    features = features.dropna(subset=["net_contagion_signal", "y_fwd_return"])
    print(f"  -> {features.shape[0]} rows with a valid TE signal")

    print("[Plot 1/2] Net Contagion Signal vs. price ...")
    plot_net_contagion_signal(
        features,
        te_xy_col="TE_X_to_Y", te_yx_col="TE_Y_to_X",
        save_path="results/net_contagion_signal.png",
    )

    print("[Phase 3/4] Training LSTM variants and running ablation study ...")
    train_df, val_df, test_df = chronological_split(features, splits["train_frac"], splits["val_frac"])
    train_cfg = TrainConfig(
        seq_len=lstm_cfg["seq_len"], hidden_size=lstm_cfg["hidden_size"],
        num_layers=lstm_cfg["num_layers"], dropout=lstm_cfg["dropout"],
        lr=lstm_cfg["lr"], weight_decay=lstm_cfg["weight_decay"],
        batch_size=lstm_cfg["batch_size"], epochs=lstm_cfg["epochs"], patience=lstm_cfg["patience"],
    )
    results = run_ablation_study(train_df, val_df, test_df, train_cfg)
    print(results.to_string())

    print("[Plot 2/2] Ablation comparison ...")
    plot_ablation_comparison(results, save_path="results/ablation_comparison.png")

    print(
        "\nSaved:\n"
        "  results/net_contagion_signal.png\n"
        "  results/ablation_comparison.png\n"
        "Embed them in README.md with:\n"
        "  ![Net Contagion Signal](results/net_contagion_signal.png)\n"
        "  ![Ablation Comparison](results/ablation_comparison.png)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--synthetic", action="store_true", help="use a synthetic dataset instead of real CSVs")
    args = parser.parse_args()
    run(config_path=args.config, synthetic=args.synthetic)
