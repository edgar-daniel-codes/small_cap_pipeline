


### Needed libraries 

# Python base 
from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Iterable, List, Optional, Union

# Data handlings 
import pandas as pd

# Finance API
try:
    import yfinance as yf
except ImportError as exc:
    raise ImportError(
        "yfinance is required. Install with: pip install yfinance"
    ) from exc


# Logging logic 
 
import logging
logger = logging.getLogger(__name__)


### Auxiliar functions 

# Normalize multiple ticker list formats 
def _normalize_tickers(tickers: Union[str, Iterable[str]]) -> List[str]:
    if isinstance(tickers, str):
        # Valid formats: "AAPL MSFT" or "AAPL,MSFT"
        tickers = tickers.replace(",", " ").split()
    out = []
    for t in tickers:
        t = str(t).strip().upper()
        if t:
            out.append(t)
    
    # de-dup preserving order
    seen = set()
    dedup = []
    for t in out:
        if t not in seen:
            seen.add(t)
            dedup.append(t)
    return dedup

# Validate correct date format 
def _validate_yyyy_mm_dd(d: str, name: str) -> str:
    try:
        datetime.strptime(d, "%Y-%m-%d")
    except Exception as exc:
        raise ValueError(f"{name} must be in YYYY-MM-DD format. Got: {d!r}") from exc
    return d

# Cache label creation for each data request in order to make it identifiable and 
# Human readable 
def _cache_key(
    tickers: List[str],
    start_date: str,
    end_date: str,
    interval: str = "1d",
    auto_adjust: bool = False,
) -> str:
    
    # stable key
    tickers_key = "_".join(tickers)
    return f"yf_{tickers_key}__{start_date}__{end_date}__{interval}__adj{int(auto_adjust)}"

# Auxiliar ensure or create directory 
def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)



# Cache reader auxiliar function 
def _read_cache(path: str) -> Optional[pd.DataFrame]:
    if not os.path.exists(path):
        return None
    try:
        return pd.read_parquet(path)
    except Exception:
        # corrupted cache: ignore
        return None

# Writing cache data 
def _write_cache(df: pd.DataFrame, path: str) -> None:
    tmp = f"{path}.tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)

# Single ticker function 
def _download_one_ticker(
    ticker: str,
    start_date: str,
    end_date: str,
    max_retries: int,
    backoff_seconds: float,
    interval: str,
    auto_adjust: bool,
) -> Optional[pd.DataFrame]:
    for attempt in range(1, max_retries + 1):
        try:
            raw = yf.download(
                tickers=ticker,
                start=start_date,
                end=end_date,
                interval=interval,
                auto_adjust=auto_adjust,
                group_by="column",
                progress=False,
                threads=False,
                keepna=True,
                )

            if raw is None or raw.empty:
                return None

            raw = raw.copy()
            raw.index = pd.to_datetime(raw.index)

            # Handle yfinance MultiIndex 
            if isinstance(raw.columns, pd.MultiIndex) and raw.columns.nlevels == 2:
                # Convert wide 
                raw = (
                    raw.rename_axis(index="date")
                    .stack(level=1, future_stack=True)   # level=1 is the ticker
                    .reset_index()
                )
            else:
                # Single-ticker 
                raw = raw.reset_index().rename(columns={"Date": "date", "Datetime": "date"})
                raw["ticker"] = str(ticker).upper()

            # Normalize column names 
            rename_map = {
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
                "Ticker":"ticker",
            }
            raw = raw.rename(columns=rename_map)

            # Ensure required columns exist
            needed = ["date", "ticker", "open", "high", "low", "close", "volume"]
            if any(c not in raw.columns for c in needed):
                return None

            # normalize date format 
            raw["date"] = pd.to_datetime(raw["date"]).dt.date.astype(str)

            # coerce numeric types 
            for c in ["open", "high", "low", "close", "volume"]:
                raw[c] = pd.to_numeric(raw[c], errors="coerce")

            raw = raw[needed].copy()

            cols_present = {c: rename_map[c] for c in raw.columns if c in rename_map}
            raw = raw.rename(columns=cols_present)

            # Keep only required; if missing, fail
            needed = ["date", "open", "high", "low", "close", "volume"]
            if any(c not in raw.columns for c in needed):
                return None

            out = raw[needed].copy()
            out["ticker"] = ticker
            out["date"] = pd.to_datetime(out["date"]).dt.date.astype(str)

            # Ensure numeric
            for c in ["open", "high", "low", "close", "volume"]:
                out[c] = pd.to_numeric(out[c], errors="coerce")

            return out

        except Exception:
            if attempt == max_retries:
                return None
            time.sleep(backoff_seconds * (2 ** (attempt - 1)))
    return None


def download_stock_data(
    tickers: Union[str, Iterable[str]],
    start_date: str,
    end_date: str,
    *,
    cache_dir: str = ".cache/yfinance",
    use_cache: bool = True,
    max_retries: int = 3,
    backoff_seconds: float = 0.75,
    interval: str = "1d",
    auto_adjust: bool = False,
    allow_partial: bool = True,
) -> pd.DataFrame:
    """
    Download daily OHLCV data for given tickers with caching and validation.

    Args:
        tickers: list of stock symbols or a single string ("AAPL MSFT" or "AAPL,MSFT")
        start_date: start date (YYYY-MM-DD), inclusive (yfinance semantics)
        end_date: end date (YYYY-MM-DD), exclusive (yfinance semantics)
        cache_dir: directory for cached parquet files
        use_cache: read/write cache
        max_retries: retries per ticker on API failure
        backoff_seconds: base backoff between retries (exponential)
        interval: yfinance interval (default "1d")
        auto_adjust: pass-through to yfinance (default False)
        allow_partial: if False, raise if any ticker fails; if True, return what succeeded

    Returns:
        DataFrame with columns: date, ticker, open, high, low, close, volume
    """

    # Normalize tickers list 
    tickers_n = _normalize_tickers(tickers)
    if not tickers_n:
        raise ValueError("tickers must contain at least one valid symbol.")

    # Validate given dates 
    start_date = _validate_yyyy_mm_dd(start_date, "start_date")
    end_date = _validate_yyyy_mm_dd(end_date, "end_date")
    if start_date >= end_date:
        raise ValueError(f"start_date must be < end_date. Got {start_date} >= {end_date}")

    # Validate output 
    _ensure_dir(cache_dir)

    # Create cache key 
    cache_name = _cache_key(
        tickers=tickers_n,
        start_date=start_date,
        end_date=end_date,
        interval=interval,
        auto_adjust=auto_adjust,
    )
    cache_path = os.path.join(cache_dir, f"{cache_name}.parquet")


    if use_cache:
        cached = _read_cache(cache_path)
        if cached is not None and not cached.empty:
            # Re-validate cached content lightly
            expected_cols = ["date", "ticker", "open", "high", "low", "close", "volume"]
            if all(c in cached.columns for c in expected_cols) and not cached[expected_cols].isna().any().any():
                return cached[expected_cols].copy()

    frames: List[pd.DataFrame] = []
    failed: List[str] = []

    # Consult individual tickers 
    for t in tickers_n:
        df_t = _download_one_ticker(
            ticker=t,
            start_date=start_date,
            end_date=end_date,
            max_retries=max_retries,
            backoff_seconds=backoff_seconds,
            interval=interval,
            auto_adjust=auto_adjust,
        )
        if df_t is None or df_t.empty:
            failed.append(t)
            continue
        frames.append(df_t)

    if not frames:
        raise RuntimeError(
            f"Failed to download any data for tickers={tickers_n} "
            f"between {start_date} and {end_date}."
        )

    out = pd.concat(frames, ignore_index=True)
    out = out[["date", "ticker", "open", "high", "low", "close", "volume"]].copy()
    out = out.sort_values(["ticker", "date"], ascending=[True, True]).reset_index(drop=True)

    if use_cache:
        _write_cache(out, cache_path)

    if failed and not allow_partial:
        raise RuntimeError(f"Failed to download data for tickers: {failed}")

    return out
