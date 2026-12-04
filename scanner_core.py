from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional
import ccxt
import numpy as np
import pandas as pd


class DataProvider(ABC):
    @abstractmethod
    def get_ohlcv(self, symbol: str, timeframe: str = "1d", limit: int = 250) -> pd.DataFrame:
        """Returns DataFrame with columns: [ts, open, high, low, close, volume] (closed bars only)."""
        pass


class CCXTProvider(DataProvider):
    def __init__(self, exchange_id: str = "kraken"):
        exchange_cls = getattr(ccxt, exchange_id)
        self.exchange = exchange_cls({"enableRateLimit": True})

    def get_ohlcv(self, symbol: str, timeframe: str = "1d", limit: int = 250) -> pd.DataFrame:
        raw = self.exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
        df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)

        # Enforce "closed bars only": drop the current incomplete daily bar
        now_utc = pd.Timestamp.now(tz="UTC")
        if timeframe == "1d":
            current_bar_open = now_utc.floor("D")
            df = df[df["ts"] < current_bar_open].copy()

        df = df.sort_values("ts").drop_duplicates(subset=["ts"]).reset_index(drop=True)
        return df


def run_quality_checks(df: pd.DataFrame) -> List[str]:
    """Basic data sanity checks per Section 4 of the brief."""
    issues = []
    if df.empty:
        return ["Empty DataFrame"]
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        issues.append("Zero or negative price detected")
    if (df["high"] < df["low"]).any():
        issues.append("High < Low detected")
    returns = df["close"].pct_change().dropna()
    if len(returns) > 10 and (returns.abs() > 5 * returns.std()).any():
        issues.append("Extreme return (>5 sigma) flagged")
    return issues


def build_weekly_bars(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Resamples closed daily bars into Monday-open UTC weekly bars."""
    df = daily_df.set_index("ts")
    weekly = df.resample("W-MON", label="left", closed="left").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        bar_count=("close", "count"),
    )
    # Keep only complete 7-day crypto weeks
    weekly = weekly[weekly["bar_count"] == 7].drop(columns=["bar_count"]).reset_index()
    return weekly


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Adds Wilder ATR(14) to the DataFrame."""
    out = df.copy()
    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / period, adjust=False).mean()
    return out


@dataclass
class Pivot:
    bar_idx: int
    ts: pd.Timestamp
    price: float
    kind: str  # 'high' or 'low'
    confirmed_at: pd.Timestamp


def detect_confirmed_pivots(df: pd.DataFrame, left: int = 3, right: int = 3) -> List[Pivot]:
    """
    Fractal pivot detector with zero lookahead.
    A pivot at index `i` is only confirmed once `i + right` bars have closed.
    """
    pivots: List[Pivot] = []
    n = len(df)
    for i in range(left, n - right):
        confirm_idx = i + right
        window_high = df["high"].iloc[i - left : i + right + 1]
        window_low = df["low"].iloc[i - left : i + right + 1]

        if df["high"].iloc[i] == window_high.max():
            pivots.append(
                Pivot(
                    bar_idx=i,
                    ts=df["ts"].iloc[i],
                    price=float(df["high"].iloc[i]),
                    kind="high",
                    confirmed_at=df["ts"].iloc[confirm_idx],
                )
            )
        if df["low"].iloc[i] == window_low.min():
            pivots.append(
                Pivot(
                    bar_idx=i,
                    ts=df["ts"].iloc[i],
                    price=float(df["low"].iloc[i]),
                    kind="low",
                    confirmed_at=df["ts"].iloc[confirm_idx],
                )
            )
    return pivots
