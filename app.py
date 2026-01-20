# app.py
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st


### Parameters (filenames)

METRICS_FILE = "./data/model_metrics.csv"
PREDICT_FILE = "./data/prediction_metrics.csv"



### IO helpers

def _read_df(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if ext == ".csv":
        return pd.read_csv(path)
    if ext in (".pkl", ".pickle"):
        return pd.read_pickle(path)
    raise ValueError(f"Unsupported file extension: {ext} (use .parquet, .csv, .pkl)")


def _read_uploaded(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith((".parquet", ".pq")):
        return pd.read_parquet(file)
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith((".pkl", ".pickle")):
        return pd.read_pickle(file)
    raise ValueError("Unsupported upload type (use .parquet, .csv, .pkl)")


def load_inputs(
    metrics_upload,
    pred_upload,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Uploads override filesystem
    metrics_df = _read_uploaded(metrics_upload) if metrics_upload is not None else _read_df(METRICS_FILE)
    pred_df = _read_uploaded(pred_upload) if pred_upload is not None else _read_df(PREDICT_FILE)
    return metrics_df, pred_df



### Validation / normalization

def normalize_metrics_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    required = {"ticker", "model"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"metrics_df missing columns: {sorted(missing)}")

    out = df.copy()
    out["ticker"] = out["ticker"].astype(str)
    out["model"] = out["model"].astype(str)

    for c in ["rmse", "mae", "r2"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    return out


def normalize_pred_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    required = {"ticker", "model", "date", "y_true", "y_pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"pred_df missing columns: {sorted(missing)}")

    out = df.copy()
    out["ticker"] = out["ticker"].astype(str)
    out["model"] = out["model"].astype(str)
    out["date"] = pd.to_datetime(out["date"], errors="coerce")

    for c in ["y_true", "y_pred", "close"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out.dropna(subset=["date"]).sort_values(["ticker", "model", "date"], kind="mergesort")
    return out



### App

st.set_page_config(page_title="Model Dashboard", layout="wide")
st.title("Stocks: Model Metrics & Predictions")

with st.sidebar:
    st.header("Inputs")
    st.code(f"METRICS_FILE = {METRICS_FILE}\nPREDICT_FILE = {PREDICT_FILE}", language="python")
    st.caption("Uploads override the files above.")
    metrics_upload = st.file_uploader("Upload metrics_df (optional)", type=["parquet", "pq", "csv", "pkl", "pickle"])
    pred_upload = st.file_uploader("Upload pred_df (optional)", type=["parquet", "pq", "csv", "pkl", "pickle"])
    refresh = st.button("Reload data")

if refresh:
    st.cache_data.clear()

@st.cache_data(show_spinner=False)
def cached_load(metrics_upload_bytes: Optional[bytes], pred_upload_bytes: Optional[bytes]):
    # Cache key uses upload bytes; if no uploads, cache on constant call
    metrics_df, pred_df = load_inputs(metrics_upload, pred_upload)  # reads METRICS_FILE/PREDICT_FILE
    return metrics_df, pred_df

try:
    metrics_df, pred_df = cached_load(
        metrics_upload.getvalue() if metrics_upload is not None else None,
        pred_upload.getvalue() if pred_upload is not None else None,
    )
    metrics_df = normalize_metrics_df(metrics_df)
    pred_df = normalize_pred_df(pred_df)
except FileNotFoundError as e:
    st.error(
        f"File not found: {e}\n\n"
        f"Place files next to app.py or upload them.\n"
        f"Expected: {METRICS_FILE} and {PREDICT_FILE}"
    )
    st.stop()
except Exception as e:
    st.error(str(e))
    st.stop()

if metrics_df.empty or pred_df.empty:
    st.warning("Provide both metrics_df and pred_df.")
    st.stop()

### Filters

tickers = sorted(set(metrics_df["ticker"]).union(set(pred_df["ticker"])))
models = sorted(set(metrics_df["model"]).union(set(pred_df["model"])))

colA, colB, colC, colD = st.columns([2, 2, 2, 2])

with colA:
    ticker_sel = st.selectbox("Ticker", options=tickers, index=0)

with colB:
    model_mode = st.radio("Model filter", options=["All models", "Single model"], horizontal=True)

with colC:
    model_sel = st.selectbox("Model", options=models, index=0, disabled=(model_mode == "All models"))

with colD:
    metric_cols = [c for c in ["rmse", "mae", "r2"] if c in metrics_df.columns]
    metric_primary = st.selectbox(
        "Primary metric",
        options=metric_cols if metric_cols else [c for c in metrics_df.columns if c not in ("ticker", "model")],
    )

m_filt = metrics_df[metrics_df["ticker"] == ticker_sel].copy()
p_filt = pred_df[pred_df["ticker"] == ticker_sel].copy()

if model_mode == "Single model":
    m_filt = m_filt[m_filt["model"] == model_sel]
    p_filt = p_filt[p_filt["model"] == model_sel]

# Date range control
min_d = pd.to_datetime(p_filt["date"].min())
max_d = pd.to_datetime(p_filt["date"].max())

dcol1, dcol2 = st.columns([1, 3])
with dcol1:
    show_close = st.checkbox("Show close (if available)", value=("close" in p_filt.columns))
with dcol2:
    date_range = st.slider(
        "Date range",
        min_value=min_d.to_pydatetime(),
        max_value=max_d.to_pydatetime(),
        value=(min_d.to_pydatetime(), max_d.to_pydatetime()),
    )

start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
p_filt = p_filt[(p_filt["date"] >= start_dt) & (p_filt["date"] <= end_dt)].copy()


### Views
tab1, tab2 = st.tabs(["Metrics", "Predictions"])

with tab1:
    st.subheader("Model metrics")
    if m_filt.empty:
        st.info("No metrics for this selection.")
    else:
        if metric_primary in m_filt.columns and pd.api.types.is_numeric_dtype(m_filt[metric_primary]):
            kcols = st.columns(min(4, max(1, len(m_filt))))
            for i, (_, row) in enumerate(m_filt.reset_index(drop=True).iterrows()):
                if i >= len(kcols):
                    break
                with kcols[i]:
                    v = row[metric_primary]
                    st.metric(label=row["model"], value="NA" if pd.isna(v) else f"{v:.6g}")

        st.dataframe(m_filt, use_container_width=True)

with tab2:
    st.subheader("Actual vs Predicted (test segment)")
    if p_filt.empty:
        st.info("No prediction rows for this selection.")
    else:
        chart_cols = ["date", "y_true", "y_pred"]
        if show_close and "close" in p_filt.columns:
            chart_cols.append("close")

        plot_df = p_filt[["model"] + chart_cols].copy()
        plot_df = plot_df.dropna(subset=["date"]).sort_values(["model", "date"], kind="mergesort")

        if model_mode == "All models":
            st.caption("Multiple models selected: choose a model to plot, or overlay all models.")
            overlay = st.checkbox("Overlay all models (y_pred)", value=False)

            if overlay:
                base = plot_df.groupby("date", as_index=False).agg(
                    y_true=("y_true", "mean"),
                    close=("close", "mean") if "close" in plot_df.columns else ("y_true", "mean"),
                )
                base = base.set_index("date")

                for m in sorted(plot_df["model"].unique()):
                    s = plot_df[plot_df["model"] == m][["date", "y_pred"]].dropna()
                    s = s.set_index("date").rename(columns={"y_pred": f"y_pred__{m}"})
                    base = base.join(s, how="left")

                cols_to_plot = ["y_true"] + [c for c in base.columns if c.startswith("y_pred__")]
                if show_close and "close" in base.columns and "close" not in cols_to_plot:
                    cols_to_plot.insert(1, "close")

                st.line_chart(base[cols_to_plot])
                st.dataframe(p_filt, use_container_width=True)
            else:
                m_plot = st.selectbox("Model to plot", options=sorted(plot_df["model"].unique()))
                sub = plot_df[plot_df["model"] == m_plot].set_index("date")
                cols_to_plot = ["y_true", "y_pred"]
                if show_close and "close" in sub.columns:
                    cols_to_plot.insert(1, "close")
                st.line_chart(sub[cols_to_plot])
                st.dataframe(sub.reset_index(), use_container_width=True)
        else:
            sub = plot_df.set_index("date")
            cols_to_plot = ["y_true", "y_pred"]
            if show_close and "close" in sub.columns:
                cols_to_plot.insert(1, "close")
            st.line_chart(sub[cols_to_plot])
            st.dataframe(p_filt, use_container_width=True)

st.caption(
    "Expected: metrics_df with ['ticker','model', metrics..., 'top10_features']; "
    "pred_df with ['ticker','model','date','y_true','y_pred', optional 'close']."
)
