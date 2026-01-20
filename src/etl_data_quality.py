
### Needed libraries 
import pandas as pd
import datetime as dt 
import numpy as np





### Auxiliar functions
def _is_reasonable_ohlcv(
    df: pd.DataFrame,
    *,
    jump_threshold: float = 0.50,
    return_report: bool = False,
):
    """
    Conservative quality gate + per-incidence reporting at (ticker, date).

    Rules:
    - No nulls in OHLCV
    - Prices > 0
    - high >= max(open, close, low)
    - low  <= min(open, close, high)
    - volume >= 0
    - Reject abs day-over-day close jump > jump_threshold (default 50%)

    Returns:
      - If return_report=False: bool
      - If return_report=True: (bool, report_df)

    report_df columns:
      ticker, date, rule, field, value, details
    """
    required = ["open", "high", "low", "close", "volume"]
    report_rows = []

    def _add_incidence(mask: pd.Series, rule: str, field: str, details: str) -> None:
        if mask is None:
            return
        if not mask.any():
            return
        cols = [c for c in ["ticker", "date", field] if c in df.columns]
        tmp = df.loc[mask, cols].copy()

        if "ticker" not in tmp.columns:
            tmp["ticker"] = None
        if "date" not in tmp.columns:
            tmp["date"] = None
        if field not in tmp.columns:
            tmp[field] = None

        tmp = tmp.rename(columns={field: "value"})
        tmp["rule"] = rule
        tmp["field"] = field
        tmp["details"] = details

        report_rows.append(tmp[["ticker", "date", "rule", "field", "value", "details"]])

    # Basic checks
    if df is None or df.empty:
        report_df = pd.DataFrame(
            [{
                "ticker": None,
                "date": None,
                "rule": "empty_dataframe",
                "field": None,
                "value": None,
                "details": "DataFrame is empty or None.",
            }]
        )
        ok = False
        return (ok, report_df) if return_report else ok

    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        report_df = pd.DataFrame(
            [{
                "ticker": None,
                "date": None,
                "rule": "schema_missing_column",
                "field": None,
                "value": None,
                "details": f"Missing required columns: {missing_cols}",
            }]
        )
        ok = False
        return (ok, report_df) if return_report else ok

    # Ensure numeric
    for c in required:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Missing values per (ticker, date, field)
    for c in required:
        _add_incidence(
            df[c].isna(),
            rule="missing_value",
            field=c,
            details="Null/NaN detected.",
        )

    # Prices > 0
    _add_incidence(
        df["open"] <= 0,
        rule="non_positive_price",
        field="open",
        details="Open must be > 0.",
    )
    _add_incidence(
        df["high"] <= 0,
        rule="non_positive_price",
        field="high",
        details="High must be > 0.",
    )
    _add_incidence(
        df["low"] <= 0,
        rule="non_positive_price",
        field="low",
        details="Low must be > 0.",
    )
    _add_incidence(
        df["close"] <= 0,
        rule="non_positive_price",
        field="close",
        details="Close must be > 0.",
    )

    # Volume >= 0
    _add_incidence(
        df["volume"] < 0,
        rule="negative_volume",
        field="volume",
        details="Volume must be >= 0.",
    )

    # OHLC relationships
    mx = df[["open", "close", "low"]].max(axis=1)
    mn = df[["open", "close", "high"]].min(axis=1)

    _add_incidence(
        df["high"] < mx,
        rule="ohlc_inconsistent",
        field="high",
        details="High must be >= max(open, close, low).",
    )
    _add_incidence(
        df["low"] > mn,
        rule="ohlc_inconsistent",
        field="low",
        details="Low must be <= min(open, close, high).",
    )

    # Close jump filter (per ticker, ordered by date)
    if "ticker" in df.columns and "date" in df.columns:
        tmp = df[["ticker", "date", "close"]].copy()
        tmp["date"] = pd.to_datetime(tmp["date"], errors="coerce")
        tmp = tmp.sort_values(["ticker", "date"])
        tmp["close_pct_change"] = tmp.groupby("ticker")["close"].pct_change()

        jump_mask = tmp["close_pct_change"].abs() > float(jump_threshold)

        if jump_mask.any():
            # Map back to original df rows 
            jump_idx = tmp.index[jump_mask]
            _add_incidence(
                df.index.isin(jump_idx),
                rule="close_jump",
                field="close",
                details=f"abs(pct_change(close)) > {jump_threshold:.2f}.",
            )
    else:
        # report a single incidence.
        report_rows.append(
            pd.DataFrame([{
                "ticker": None,
                "date": None,
                "rule": "close_jump_skipped",
                "field": "close",
                "value": None,
                "details": "Jump check skipped because 'ticker' and/or 'date' column is missing.",
            }])
        )

    report_df = (
        pd.concat(report_rows, ignore_index=True)
        if report_rows
        else pd.DataFrame(columns=["ticker", "date", "rule", "field", "value", "details"])
    )

    ok = report_df.empty

    return (ok, report_df) if return_report else ok






def fill_missing_tradeable_days_linear(
    df: pd.DataFrame,
    start_date: str,
    end_date: str,
    *,
    calendar: str | None = "NYSE",
) -> pd.DataFrame:
    """
    Ensure complete tradeable-day OHLCV per ticker by reindexing to all tradeable days
    in [start_date, end_date) and linearly interpolating missing values.

    Expected input columns:
      date, ticker, open, high, low, close, volume

    Output:
      Same columns, complete per (ticker, tradeable day). Volume is rounded down and clipped >= 0.
    """
    required = ["date", "ticker", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Input df missing required columns: {missing}")

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="raise")

    # Build tradeable days
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)

    try:
        if calendar is None:
            raise RuntimeError("calendar disabled")
        import pandas_market_calendars as mcal  # optional dependency
        cal = mcal.get_calendar(calendar)
        sched = cal.schedule(start_date=start, end_date=end - pd.Timedelta(days=1))
        trade_days = pd.DatetimeIndex(sched.index)
    except Exception:
        # Fallback: business days
        trade_days = pd.bdate_range(start=start, end=end - pd.Timedelta(days=1), freq="B")

    out_frames = []
    num_cols = ["open", "high", "low", "close", "volume"]

    for tkr, g in work.groupby("ticker", sort=True):
        g = (
            g.sort_values("date")
             .drop_duplicates(subset=["date"], keep="last")
             .set_index("date")
        )

        # Reindex to tradeable days and interpolate
        full = g.reindex(trade_days)
        full["ticker"] = tkr

        full[num_cols] = full[num_cols].astype(float)
        full[num_cols] = full[num_cols].interpolate(method="time", limit_direction="both")
        full[num_cols] = full[num_cols].ffill().bfill()

        # Volume handling
        full["volume"] = np.floor(full["volume"].clip(lower=0.0)).astype("int64")

        full = full.reset_index().rename(columns={"index": "date"})
        full["date"] = full["date"].dt.date.astype(str)

        out_frames.append(full[required])

    return pd.concat(out_frames, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
