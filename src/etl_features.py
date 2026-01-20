from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def engineer_ohlcv_features(
    df: pd.DataFrame,
    *,
    ticker_col: Optional[str] = "ticker",
    date_col: Optional[str] = "date",
) -> pd.DataFrame:
    """
    Engineers OHLCV features with no look-ahead bias.

    Sector benchmark is computed as the cross-sectional mean close across the
    provided ticker set for each date

    Output features (10 total):
      Momentum/Trend (4):
        - roc_20
        - trend_accel_20 (10d ROC difference)
        - kaufman_er_20
        - range_mom_20
      Volatility (3):
        - atr20_norm
        - vol_ratio_std10_std30
        - range_vol
      Volume (3):
        - vol_surge
        - vol_price_confirm
        - vol_trend_5_20
      Relative Strength (1):
        - sector_rel_mom_20

    Requirements:
      - No look-ahead bias: uses shift(1) where needed for denominators
      - Handles beginning-of-series via min_periods
      - Features are mostly ratios/normalized by construction
    """
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"df is missing required columns: {missing}")

    x = df.copy()

    has_ticker = bool(ticker_col) and (ticker_col in x.columns)
    has_date = bool(date_col) and (date_col in x.columns)

    if not has_date:
        raise ValueError("date_col must be present to compute sector benchmark safely.")

    x[date_col] = pd.to_datetime(x[date_col], errors="coerce")
    sort_cols = ([ticker_col] if has_ticker else []) + [date_col]
    x = x.sort_values(sort_cols, kind="mergesort")

    if not has_ticker:
        # Single series - sector benchmark is the series itself - relative strength becomes 0
        x[ticker_col] = "__single__"
        has_ticker = True

    def _atr_rolling(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
        prev_close = close.shift(1)
        tr = pd.concat(
            [
                (high - low).abs(),
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        # Rolling mean uses only values up to t (no future)
        return tr.rolling(window=window, min_periods=window).mean()

    def _engineer_one(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()
        close = g["close"].astype(float)
        high = g["high"].astype(float)
        low = g["low"].astype(float)
        volume = g["volume"].astype(float)

        # Momentum/Trend

        # Price Momentum: 20-day ROC
        g["roc_20"] = close / close.shift(20) - 1.0

        # Trend Acceleration: (Close_t/Close_{t-10}) - (Close_{t-10}/Close_{t-20})
        g["trend_accel_20"] = (close / close.shift(10)) - (close.shift(10) / close.shift(20))

        # Efficiency Ratio (Kaufman ER, 20d):
        # |Close_t - Close_{t-20}| / sum_{i=t-19..t} |Close_i - Close_{i-1}|
        abs_change_20 = (close - close.shift(20)).abs()
        path = close.diff().abs().rolling(window=20, min_periods=20).sum()
        g["kaufman_er_20"] = abs_change_20 / path.replace(0.0, np.nan)

        # Range Momentum: (High_t - Low_t) / (High_{t-20} - Low_{t-20}) - 1
        hl = (high - low)
        g["range_mom_20"] = hl / hl.shift(20) - 1.0

        # Volatility


        # Normalized ATR: ATR(20) / Close_t
        atr20 = _atr_rolling(high, low, close, window=20)
        g["atr20_norm"] = atr20 / close.replace(0.0, np.nan)

        # Volatility Ratio: Std(Close,10) / Std(Close,30)
        std10 = close.rolling(window=10, min_periods=10).std()
        std30 = close.rolling(window=30, min_periods=30).std()
        g["vol_ratio_std10_std30"] = std10 / std30.replace(0.0, np.nan)

        # Range Volatility: (High_t - Low_t) / SMA(High-Low,20)_{t-1}
        hl_sma20_past = hl.shift(1).rolling(window=20, min_periods=20).mean()
        g["range_vol"] = hl / hl_sma20_past.replace(0.0, np.nan)

        # Volume

        vol_sma20_past = volume.shift(1).rolling(window=20, min_periods=20).mean()

        # Volume Surge: Volume_t / SMA(Volume,20)_{t-1} - 1
        g["vol_surge"] = volume / vol_sma20_past.replace(0.0, np.nan) - 1.0

        # Volume-Price Confirmation: Sign(delta_close) * (Volume_t / SMA(Volume,20)_{t-1})
        sign = np.sign(close.diff())
        g["vol_price_confirm"] = sign * (volume / vol_sma20_past.replace(0.0, np.nan))

        # Volume Trend: SMA(Volume,5)_t / SMA(Volume,20)_t - 1
        vol_sma5 = volume.rolling(window=5, min_periods=5).mean()
        vol_sma20 = volume.rolling(window=20, min_periods=20).mean()
        g["vol_trend_5_20"] = vol_sma5 / vol_sma20.replace(0.0, np.nan) - 1.0

        return g

    out = x.groupby(ticker_col, group_keys=False).apply(_engineer_one)

    # Relative Strength vs "Sector ETF" proxy
    
    # Note : Sector_ETF_t = mean(close) across tickers for each date
    
    # Sector-Relative Momentum: (Close_t/Close_{t-20}) / (Sector_ETF_t/Sector_ETF_{t-20}) - 1
    
    sector = (
        out.groupby(date_col, as_index=False)["close"]
        .mean()
        .rename(columns={"close": "sector_close"})
        .sort_values(date_col, kind="mergesort")
    )
    sector["sector_roc_20"] = sector["sector_close"] / sector["sector_close"].shift(20) - 1.0

    out = out.merge(sector[[date_col, "sector_close", "sector_roc_20"]], on=date_col, how="left")

    asset_roc20 = out["close"].astype(float) / out["close"].astype(float).groupby(out[ticker_col]).shift(20) - 1.0

    # Asset ROC already computed as roc_20, but this keeps merge-independent correctness.
    out["sector_rel_mom_20"] = (1.0 + asset_roc20) / (1.0 + out["sector_roc_20"]) - 1.0

    out = out.drop(columns=["sector_close", "sector_roc_20"])


    return out



def test_no_leakage(engineer_fn, df: pd.DataFrame, *, ticker_col="ticker", date_col="date"):
    """
    Verify that engineered features at time t do not depend on data after time t.

    Method:
      - Compute features on original df.
      - For each ticker, pick a cutoff index (not too early).
      - Perturb ONLY rows strictly after the cutoff.
      - Recompute features.
      - Assert features up to cutoff are unchanged for that ticker.

    Causal-invariance test: future perturbations should not affect past features.
    """

    # --- prep / deterministic noise ---
    rng = np.random.default_rng(999)

    d0 = df.copy()
    d0[date_col] = pd.to_datetime(d0[date_col], errors="coerce")
    d0 = d0.sort_values([ticker_col, date_col], kind="mergesort").reset_index(drop=True)

    out0 = engineer_fn(d0).copy()

    # Determine which columns are engineered features 
    base_cols = {ticker_col, date_col, "open", "high", "low", "close", "volume"}
    feature_cols = [c for c in out0.columns if c not in base_cols]
    if not feature_cols:
        raise AssertionError("No engineered feature columns detected.")

    # Sanity: ensure alignment
    key_cols = [ticker_col, date_col]
    out0_keys = out0[key_cols]
    if not out0_keys.equals(d0[key_cols]):
        # If engineer_fn reorders rows, enforce a stable merge-based compare
        out0 = out0.sort_values(key_cols, kind="mergesort").reset_index(drop=True)
        d0 = d0.sort_values(key_cols, kind="mergesort").reset_index(drop=True)

    # Build a perturbed copy
    d1 = d0.copy()

    # Choose cutoff per ticker: use ~70% point, but ensure enough history for 30-day windows
    min_history = 35  # covers 30d std + 20d features + shift(1) denominators
    for tkr, idx in d0.groupby(ticker_col).groups.items():
        idx = np.asarray(list(idx))
        if idx.size <= min_history + 5:
            # too short to test meaningfully; skip
            continue

        cutoff_pos = int(idx.size * 0.70)
        cutoff_i = idx[cutoff_pos]

        # Perturb strictly future rows for that ticker (positions > cutoff_pos)
        future_idx = idx[cutoff_pos + 1 :]

        # Apply strong perturbations so any leakage becomes obvious
        for col in ["open", "high", "low", "close"]:
            d1.loc[future_idx, col] = d1.loc[future_idx, col].to_numpy() * (1.0 + rng.normal(0, 0.25, size=future_idx.size))
        d1.loc[future_idx, "volume"] = np.abs(
            d1.loc[future_idx, "volume"].to_numpy() * (1.0 + rng.normal(0, 0.75, size=future_idx.size))
        )

    out1 = engineer_fn(d1).copy()

    # Compare by keys to avoid any ordering differences
    out0 = out0.sort_values(key_cols, kind="mergesort").reset_index(drop=True)
    out1 = out1.sort_values(key_cols, kind="mergesort").reset_index(drop=True)

    # Verify keys match
    if not out0[key_cols].equals(out1[key_cols]):
        raise AssertionError("Engineered outputs are not aligned on keys; cannot compare leakage reliably.")

    # Now enforce: for each ticker, all feature values up to cutoff date are unchanged
    # We recompute the same cutoff dates from the original df.
    for tkr, g in d0.groupby(ticker_col, sort=False):
        g = g.sort_values(date_col, kind="mergesort").reset_index(drop=True)
        if len(g) <= min_history + 5:
            continue

        cutoff_pos = int(len(g) * 0.70)
        cutoff_date = g.loc[cutoff_pos, date_col]

        mask_past = (out0[ticker_col] == tkr) & (out0[date_col] <= cutoff_date)

        a = out0.loc[mask_past, feature_cols]
        b = out1.loc[mask_past, feature_cols]

        # Use exact equality for deterministic rolling; allow tiny float tolerance where needed
        if not np.allclose(
            a.to_numpy(dtype=float),
            b.to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-12,
            equal_nan=True,
        ):
            # Identify first offending cell to aid debugging
            diff = ~(np.isclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True))
            bad_locs = np.argwhere(diff.to_numpy())
            i, j = bad_locs[0]
            raise AssertionError(
                f"Leakage detected for ticker={tkr}. "
                f"Feature '{feature_cols[j]}' changed in the past region (<= cutoff)."
            )
