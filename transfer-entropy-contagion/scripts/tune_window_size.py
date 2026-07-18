"""
tune_window_size.py
--------------------
Diagnostic for choosing `transfer_entropy.rolling_window` in config.yaml.

Computes the Net Contagion Signal at several candidate window sizes over
the same DVI series and reports how much each estimate moves around, so
you can pick a window that's stable without being so long it smears out
the timing resolution you actually care about.

Rule of thumb this script encodes: as `window` grows, the signal's
across-time std should visibly flatten out and it should stop flipping
sign purely on estimator noise. Pick the smallest window past the point
where std stops dropping much -- that's your stability/resolution
sweet spot. If std is still falling sharply at your largest candidate,
add larger windows to --windows and re-run.

Usage:
    # against real DVI series (CSV with a timestamp index column + one
    # value column, e.g. what you'd get from exporting features['x_dvi']):
    python scripts/tune_window_size.py --dvi-x data/processed/x_dvi.csv --dvi-y data/processed/y_dvi.csv

    # with no data yet -- runs on a synthetic coupled series so you can
    # see the expected shape of the report before you have real DVI data:
    python scripts/tune_window_size.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.entropy.ksg_transfer_entropy import rolling_net_contagion_signal


def synthetic_dvi(n: int = 3000, seed: int = 0):
    """A synthetic DVI-like pair where X truly drives Y, purely so this
    script has something sensible to show before real data exists."""
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    y = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.5 * x[t - 1] + rng.normal(scale=1.0)
        y[t] = 0.5 * y[t - 1] + 0.6 * x[t - 1] + rng.normal(scale=1.0)
    idx = pd.date_range("2026-01-02 09:30", periods=n, freq="1min")
    return pd.Series(np.tanh(x * 0.3), index=idx), pd.Series(np.tanh(y * 0.3), index=idx)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dvi-x", type=str, default=None, help="CSV: timestamp index + one DVI column")
    parser.add_argument("--dvi-y", type=str, default=None)
    parser.add_argument("--windows", nargs="+", type=int, default=[50, 100, 150, 200, 300, 400])
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--step", type=int, default=5)
    args = parser.parse_args()

    if args.dvi_x and args.dvi_y:
        x = pd.read_csv(args.dvi_x, index_col=0, parse_dates=True).iloc[:, 0]
        y = pd.read_csv(args.dvi_y, index_col=0, parse_dates=True).iloc[:, 0]
        print(f"Loaded real DVI series: x={len(x)} rows, y={len(y)} rows")
    else:
        print("No --dvi-x/--dvi-y given -- using a synthetic coupled series "
              "so you can see the expected report shape before you have real data.\n")
        x, y = synthetic_dvi()

    header = f"{'window':>8} {'n_estimates':>12} {'mean_signal':>13} {'std_signal':>11} {'pct_sign_flips':>15}"
    print(header)
    print("-" * len(header))

    prev_std = None
    for w in args.windows:
        try:
            df = rolling_net_contagion_signal(x, y, window=w, step=args.step, k=args.k, random_state=0)
        except ValueError as e:
            print(f"{w:>8}   (skipped: {e})")
            continue

        sig = df["Net_Contagion_Signal"].dropna()
        if len(sig) < 2:
            print(f"{w:>8}   (too few estimates at this window/step to assess stability)")
            continue

        mean_sig = sig.mean()
        std_sig = sig.std()
        sign_flip_rate = (np.sign(sig).diff().abs() > 0).mean()

        marker = ""
        if prev_std is not None and prev_std > 0:
            drop = (prev_std - std_sig) / prev_std
            if drop < 0.10:
                marker = "  <- std roughly flattened here"
        prev_std = std_sig

        print(f"{w:>8} {len(sig):>12} {mean_sig:>13.5f} {std_sig:>11.5f} {sign_flip_rate:>14.1%}{marker}")

    print(
        "\nPick the smallest window marked as 'flattened' -- larger windows past "
        "that point mostly just cost you timing resolution (one estimate every "
        f"--step={args.step} bars, averaged over the trailing `window` bars) "
        "without meaningfully reducing estimator noise."
    )


if __name__ == "__main__":
    main()
