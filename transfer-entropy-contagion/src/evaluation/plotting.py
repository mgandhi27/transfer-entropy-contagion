"""
plotting.py
-----------
Static matplotlib plots for the project's two headline results:

1. `plot_net_contagion_signal` -- Asset X vs Asset Y price action on top,
   TE_X->Y / TE_Y->X / Net Contagion Signal on the bottom, sharing a time
   axis. This is the plot that answers "does the signal actually show
   the source leading the target."

2. `plot_ablation_comparison` -- grouped bar chart of RMSE and directional
   F1-score, baseline LSTM vs. LSTM+TE, from Phase 4's ablation study.

Both save a PNG to disk (for embedding directly in the README on GitHub,
which does not render interactive Plotly HTML) and return the Figure in
case you want to keep iterating on it interactively (e.g. in a notebook).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import pandas as pd


def plot_net_contagion_signal(
    features: pd.DataFrame,
    x_price_col: str = "x_close",
    y_price_col: str = "y_close",
    te_xy_col: Optional[str] = None,
    te_yx_col: Optional[str] = None,
    signal_col: str = "net_contagion_signal",
    x_label: str = "Asset X",
    y_label: str = "Asset Y",
    title: str = "Order Flow Contagion: Net Contagion Signal vs. Price",
    save_path: Union[str, Path] = "results/net_contagion_signal.png",
) -> plt.Figure:
    """
    features must be indexed by timestamp and contain at least
    x_price_col, y_price_col, and signal_col. te_xy_col/te_yx_col are
    optional -- if the raw rolling_net_contagion_signal() output columns
    ("TE_X_to_Y", "TE_Y_to_X") were merged in, pass them to show both
    directional legs, not just the net.
    """
    fig, (ax_price, ax_te) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]}
    )

    # --- top panel: normalized price paths ---
    x_norm = features[x_price_col] / features[x_price_col].iloc[0] * 100
    y_norm = features[y_price_col] / features[y_price_col].iloc[0] * 100
    ax_price.plot(features.index, x_norm, label=x_label, linewidth=1.2, color="#1f77b4")
    ax_price.plot(features.index, y_norm, label=y_label, linewidth=1.2, color="#ff7f0e")
    ax_price.set_ylabel("Price (indexed to 100)")
    ax_price.legend(loc="upper left")
    ax_price.set_title(title)
    ax_price.grid(alpha=0.25)

    # --- bottom panel: TE legs + net signal ---
    if te_xy_col and te_xy_col in features.columns:
        ax_te.plot(
            features.index, features[te_xy_col],
            label=f"TE {x_label}->{y_label}", linewidth=0.9, color="#1f77b4", alpha=0.55,
        )
    if te_yx_col and te_yx_col in features.columns:
        ax_te.plot(
            features.index, features[te_yx_col],
            label=f"TE {y_label}->{x_label}", linewidth=0.9, color="#ff7f0e", alpha=0.55,
        )

    ax_te.axhline(0, color="black", linewidth=0.6)
    ax_te.plot(
        features.index, features[signal_col],
        label="Net Contagion Signal", linewidth=1.6, color="#2ca02c",
    )
    ax_te.fill_between(
        features.index, features[signal_col], 0,
        where=(features[signal_col] >= 0), color="#2ca02c", alpha=0.15,
        label=f"{x_label} leading",
    )
    ax_te.fill_between(
        features.index, features[signal_col], 0,
        where=(features[signal_col] < 0), color="#d62728", alpha=0.15,
        label=f"{y_label} leading",
    )
    ax_te.set_ylabel("Transfer Entropy (nats)")
    ax_te.set_xlabel("Time")
    ax_te.legend(loc="upper left", ncol=2, fontsize=8)
    ax_te.grid(alpha=0.25)

    fig.autofmt_xdate()
    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    return fig


def plot_ablation_comparison(
    results: pd.DataFrame,
    title: str = "Ablation Study: LSTM + Transfer Entropy vs. Baseline",
    save_path: Union[str, Path] = "results/ablation_comparison.png",
) -> plt.Figure:
    """
    results must be the DataFrame returned by
    src.evaluation.backtest.run_ablation_study -- indexed by variant
    label, with 'rmse' and 'directional_f1' columns.
    """
    labels = results.index.tolist()
    rmse = results["rmse"].values
    f1 = results["directional_f1"].values

    fig, (ax_rmse, ax_f1) = plt.subplots(1, 2, figsize=(11, 4.5))

    colors = ["#2ca02c" if "Transfer Entropy" in lbl else "#7f7f7f" for lbl in labels]

    ax_rmse.bar(labels, rmse, color=colors)
    ax_rmse.set_title("RMSE (5-min fwd return) -- lower is better")
    ax_rmse.set_ylabel("RMSE")
    ax_rmse.tick_params(axis="x", rotation=15)
    for i, v in enumerate(rmse):
        ax_rmse.text(i, v, f"{v:.5f}", ha="center", va="bottom", fontsize=9)
    ax_rmse.grid(axis="y", alpha=0.25)

    ax_f1.bar(labels, f1, color=colors)
    ax_f1.set_title("Directional F1-score -- higher is better")
    ax_f1.set_ylabel("F1")
    ax_f1.set_ylim(0, 1)
    ax_f1.tick_params(axis="x", rotation=15)
    for i, v in enumerate(f1):
        ax_f1.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax_f1.grid(axis="y", alpha=0.25)

    fig.suptitle(title)
    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    return fig
