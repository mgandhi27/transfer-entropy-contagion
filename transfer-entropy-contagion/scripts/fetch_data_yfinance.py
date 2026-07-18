"""
fetch_data_yfinance.py
-----------------------
Pulls 1-minute OHLCV bars for two tickers from Yahoo Finance (via the
`yfinance` package) and writes them to data/raw/ in exactly the schema
`src/data_engineering/ingest.py` expects: timestamp, open, high, low,
close, volume.

LIMITATION -- read before you rely on this for anything but a quick
end-to-end smoke test: Yahoo Finance only serves 1-minute intraday bars
for roughly the trailing 7-8 calendar days, and yfinance enforces this
server-side (`period` longer than "7d" with `interval="1m"` raises).
That's enough to validate the whole pipeline runs correctly on real
prints, but nowhere near enough history to train or evaluate the LSTM
seriously. For a real backtest, point `config.yaml` at Polygon.io or
Alpaca historical bar exports instead, both of which serve years of
1-minute history.

Usage:
    python scripts/fetch_data_yfinance.py --tickers SPY QQQ --period 7d
    python scripts/fetch_data_yfinance.py --tickers SPY QQQ --period 5d --outdir data/raw
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def fetch_one(ticker: str, period: str, interval: str) -> pd.DataFrame:
    """
    Downloads one ticker's bars and reshapes them into the flat
    (timestamp, open, high, low, close, volume) schema, regardless of
    which column-header shape this yfinance version returns (plain
    Index vs. MultiIndex -- this has changed across yfinance releases).
    """
    import yfinance as yf  # imported lazily so the rest of the repo has no hard yfinance dependency

    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError(
            f"yfinance returned no data for {ticker} (period={period}, interval={interval}). "
            f"Note 1m data is only available for the trailing ~7-8 days."
        )

    # Some yfinance versions return a MultiIndex column header even for a
    # single ticker (e.g. ('Close', 'SPY')); flatten defensively either way.
    if isinstance(df.columns, pd.MultiIndex):
        # figure out which level holds the OHLCV field names
        level0 = set(df.columns.get_level_values(0))
        if {"Open", "High", "Low", "Close", "Volume"}.issubset(level0):
            df.columns = df.columns.get_level_values(0)
        else:
            df.columns = df.columns.get_level_values(-1)

    df = df.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    df.index.name = "timestamp"
    df = df.reset_index()[["timestamp", "open", "high", "low", "close", "volume"]]
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs=2, required=True, metavar=("SOURCE", "TARGET"))
    parser.add_argument("--period", default="7d", help="yfinance period string, max '7d' for 1m interval")
    parser.add_argument("--interval", default="1m")
    parser.add_argument("--outdir", default="data/raw")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for ticker in args.tickers:
        print(f"Fetching {ticker} ({args.interval}, period={args.period}) ...")
        df = fetch_one(ticker, args.period, args.interval)
        out_path = outdir / f"{ticker}_1min.csv"
        df.to_csv(out_path, index=False)
        print(f"  -> saved {len(df)} rows to {out_path}")

    print(
        "\nDone. Point config.yaml's data.source_csv / data.target_csv at these "
        "files (or rename to match) before running scripts/run_pipeline.py."
    )


if __name__ == "__main__":
    main()
