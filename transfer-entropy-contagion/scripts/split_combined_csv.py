"""
split_combined_csv.py
----------------------
Some data sources (this project's Kaggle SPY/QQQ export included) ship
multiple tickers in one long-format CSV with an `instrument` column
rather than one file per ticker. `ingest.py` expects one file per
ticker, so this splits a combined file back out.

Usage:
    python scripts/split_combined_csv.py \
        --input data/raw/clean_SPY_QQQ_combined.csv \
        --instrument-col instrument \
        --outdir data/raw
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--instrument-col", default="instrument")
    parser.add_argument("--outdir", default="data/raw")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if args.instrument_col not in df.columns:
        raise ValueError(f"'{args.instrument_col}' column not found in {args.input}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for ticker, sub in df.groupby(args.instrument_col):
        out_path = outdir / f"{ticker}_1min.csv"
        sub.drop(columns=[args.instrument_col]).to_csv(out_path, index=False)
        print(f"  {ticker}: {len(sub)} rows -> {out_path}")


if __name__ == "__main__":
    main()
