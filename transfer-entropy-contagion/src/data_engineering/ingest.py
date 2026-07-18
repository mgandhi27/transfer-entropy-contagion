"""
ingest.py
---------
Phase 1: Data Engineering.

Loads 1-minute OHLCV bars for two assets (e.g. SPY, QQQ) from Polygon.io /
Alpaca / Yahoo Finance CSV exports, and constructs the Directional Volume
Imbalance (DVI): our continuous, Level-2-free proxy for order-flow
pressure, which becomes the input variable to the Phase 2 Transfer
Entropy engine.

DVI methodology
---------------
Without a limit order book we cannot observe which side initiated each
trade. We approximate this with a bar-level tick rule (the standard
low-frequency stand-in used throughout the market microstructure
literature when only trade/quote bars are available, not raw ticks):

    sign_t = sign(close_t - close_{t-1})      (zero-change bars inherit
                                                the prior sign)
    signed_volume_t = sign_t * volume_t

    DVI_t = rolling_sum(signed_volume, window) / rolling_sum(volume, window)

DVI_t in [-1, 1]. DVI_t = +1 means all recent volume in the window printed
on up-ticks (aggressive buying pressure); -1 means the reverse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"timestamp", "open", "high", "low", "close", "volume"}

# Real-world exports (TradingView, thinkorswim, various Kaggle dumps) use
# a range of column names for the same fields -- map the common variants
# onto our canonical schema rather than forcing every source to be
# pre-cleaned by hand.
COLUMN_ALIASES = {
    "time": "timestamp",
    "datetime": "timestamp",
    "date": "timestamp",
    "vol": "volume",
}


def load_ohlcv_csv(path: Union[str, Path], tz: str = "America/New_York") -> pd.DataFrame:
    """
    Load a 1-minute OHLCV CSV. Expects (case-insensitive, alias-tolerant --
    see COLUMN_ALIASES) columns: timestamp, open, high, low, close, volume.
    Any extra columns (indicators, pivot points, etc.) are silently dropped.

    Works directly with Polygon.io aggregate exports, Alpaca bar exports,

    and yfinance's `.history(interval="1m")` output saved to CSV (rename
    the 'Datetime' column to 'timestamp' first if using yfinance).
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns=COLUMN_ALIASES)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates(subset="timestamp")
    df = df.set_index("timestamp")

    try:
        df.index = df.index.tz_convert(tz)
    except Exception:
        # already tz-naive or an unrecognized tz string; leave as-is
        pass

    return df[["open", "high", "low", "close", "volume"]].astype(float)


def restrict_to_regular_session(
    df: pd.DataFrame, start: str = "09:30", end: str = "16:00"
) -> pd.DataFrame:
    """
    Drop pre-/post-market bars. Overnight and auction-driven gaps have
    very different microstructure dynamics than continuous regular-hours
    trading, and mixing them in will bias both the DVI and TE estimates.
    """
    return df.between_time(start, end)


def tick_rule_sign(close: pd.Series) -> pd.Series:
    """
    Classify each bar using the tick rule: sign(close_t - close_{t-1}).
    A zero price change inherits the sign of the last nonzero change
    (standard tick-rule convention). The first bar is neutral (0).
    """
    diff = close.diff()
    sign = np.sign(diff)
    sign = sign.replace(0, np.nan).ffill().fillna(0.0)
    return sign


def directional_volume_imbalance(df: pd.DataFrame, window: int = 5) -> pd.Series:
    """
    Compute the rolling Directional Volume Imbalance (DVI) described in
    the module docstring. `window` is in bars (e.g. window=5 on 1-minute
    bars is a trailing 5-minute imbalance).
    """
    sign = tick_rule_sign(df["close"])
    signed_volume = sign * df["volume"]

    num = signed_volume.rolling(window, min_periods=window).sum()
    den = df["volume"].rolling(window, min_periods=window).sum().replace(0, np.nan)

    return (num / den).fillna(0.0).rename("dvi")


def log_return(close: pd.Series, periods: int = 1) -> pd.Series:
    return np.log(close / close.shift(periods))


def build_feature_frame(
    df_x: pd.DataFrame,
    df_y: pd.DataFrame,
    dvi_window: int = 5,
    forward_return_horizon: int = 5,
) -> pd.DataFrame:
    """
    Align Asset X (source / leading candidate) and Asset Y (target /
    lagging candidate) on a shared timestamp index and assemble the base
    feature frame consumed by Phase 2 (TE) and Phase 3 (LSTM).

    Columns produced:
      x_close, x_volume, x_dvi, x_ret_1m
      y_close, y_volume, y_dvi, y_ret_1m
      y_fwd_return   -- log return of Y, `forward_return_horizon` bars
                         ahead; this is the Phase 3 regression target.
    """
    x = df_x.copy()
    y = df_y.copy()

    x["dvi"] = directional_volume_imbalance(x, dvi_window)
    y["dvi"] = directional_volume_imbalance(y, dvi_window)

    x["ret_1m"] = log_return(x["close"])
    y["ret_1m"] = log_return(y["close"])

    y["fwd_return"] = np.log(y["close"].shift(-forward_return_horizon) / y["close"])

    common_index = x.index.intersection(y.index)

    merged = pd.DataFrame(index=common_index)
    merged["x_close"] = x.loc[common_index, "close"]
    merged["x_volume"] = x.loc[common_index, "volume"]
    merged["x_dvi"] = x.loc[common_index, "dvi"]
    merged["x_ret_1m"] = x.loc[common_index, "ret_1m"]
    merged["y_close"] = y.loc[common_index, "close"]
    merged["y_volume"] = y.loc[common_index, "volume"]
    merged["y_dvi"] = y.loc[common_index, "dvi"]
    merged["y_ret_1m"] = y.loc[common_index, "ret_1m"]
    merged["y_fwd_return"] = y.loc[common_index, "fwd_return"]

    merged = merged.dropna(subset=["x_close", "y_close"])
    return merged
