from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


@dataclass
class ModelResult:
    model_name: str
    model: Any
    metrics: Dict[str, float]
    top_features: List[Tuple[str, float]]
    y_pred: np.ndarray
    y_true: np.ndarray


def train_model(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    time_index: Optional[pd.Series] = None,
    lstm_lookback: int = 20,
    xgb_params: Optional[Dict[str, Any]] = None,
    random_seed: int = 42,
) -> Dict[str, ModelResult]:
    """
    Train 3 models (Linear Regression, XGBoost, LSTM) with time-based split:
      - Train: first 60% (time-ordered)
      - Val: next 20%
      - Test: final 20%

    Returns:
      dict of ModelResult keyed by model name, each including:
        - model object
        - test metrics
        - top 10 features by importance (or coefficients)
        - y_true and y_pred on the test set
          (for LSTM, y_true/y_pred are aligned to the sequence test targets)
    """
    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a pandas DataFrame.")
    if not isinstance(target, (pd.Series, pd.DataFrame)):
        raise TypeError("target must be a pandas Series (preferred).")

    if isinstance(target, pd.DataFrame):
        if target.shape[1] != 1:
            raise ValueError("target DataFrame must have exactly 1 column.")
        target = target.iloc[:, 0]

    if len(features) != len(target):
        raise ValueError("features and target must have the same number of rows.")

    X = features.copy()
    y = target.copy()

    # Order by time if provided; otherwise assume current order is time-ordered
    if time_index is not None:
        t = pd.to_datetime(time_index, errors="coerce")
        order = np.argsort(t.to_numpy())
        X = X.iloc[order].reset_index(drop=True)
        y = y.iloc[order].reset_index(drop=True)

    # Drop rows with any NaNs in X or y
    data = pd.concat([X, y.rename("target")], axis=1).dropna(axis=0).reset_index(drop=True)
    X = data.drop(columns=["target"])
    y = data["target"]

    n = len(data)
    if n < 50:
        raise ValueError(f"Not enough rows after dropping NaNs: n={n}")

    n_train = int(n * 0.60)
    n_val = int(n * 0.20)

    X_train, y_train = X.iloc[:n_train], y.iloc[:n_train]
    X_val, y_val = X.iloc[n_train : n_train + n_val], y.iloc[n_train : n_train + n_val]
    X_test, y_test = X.iloc[n_train + n_val :], y.iloc[n_train + n_val :]

    def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        return {
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }

    results: Dict[str, ModelResult] = {}

    
    # Linear Regression

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    pred_lr = lr.predict(X_test).astype(float)

    coef = np.asarray(lr.coef_, dtype=float)
    top_idx = np.argsort(np.abs(coef))[::-1][:10]
    top_features_lr = [(X.columns[i], float(coef[i])) for i in top_idx]

    results["linear_regression"] = ModelResult(
        model_name="linear_regression",
        model=lr,
        metrics=_metrics(y_test.to_numpy(dtype=float), pred_lr),
        top_features=top_features_lr,
        y_pred=pred_lr,
        y_true=y_test.to_numpy(dtype=float),
    )

    # XGBoost

    try:
        import xgboost as xgb  # type: ignore
    except Exception as e:
        raise ImportError("xgboost is required. Install with: pip install xgboost") from e

    params = {
        "n_estimators": 800,
        "max_depth": 5,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "random_state": random_seed,
        "objective": "reg:squarederror",
    }
    if xgb_params:
        params.update(xgb_params)

    xgb_model = xgb.XGBRegressor(**params)
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    pred_xgb = xgb_model.predict(X_test).astype(float)

    booster = xgb_model.get_booster()
    score = booster.get_score(importance_type="gain")
    imp = np.zeros(X.shape[1], dtype=float)
    for k, v in score.items():
        if k.startswith("f"):
            j = int(k[1:])
            if 0 <= j < len(imp):
                imp[j] = float(v)

    if imp.sum() == 0.0:
        imp = np.asarray(getattr(xgb_model, "feature_importances_", np.zeros(X.shape[1])))

    top_idx = np.argsort(imp)[::-1][:10]
    top_features_xgb = [(X.columns[i], float(imp[i])) for i in top_idx]

    results["xgboost"] = ModelResult(
        model_name="xgboost",
        model=xgb_model,
        metrics=_metrics(y_test.to_numpy(dtype=float), pred_xgb),
        top_features=top_features_xgb,
        y_pred=pred_xgb,
        y_true=y_test.to_numpy(dtype=float),
    )

    # LSTM

    try:
        import tensorflow as tf  # type: ignore
        from tensorflow.keras import Sequential  # type: ignore
        from tensorflow.keras.layers import LSTM, Dense, Dropout  # type: ignore
    except Exception as e:
        raise ImportError("tensorflow is required. Install with: pip install tensorflow") from e

    # Scale using train-only stats (avoid leakage)
    X_train_np = X_train.to_numpy(dtype=float)
    mu = X_train_np.mean(axis=0)
    sigma = X_train_np.std(axis=0)
    sigma = np.where(sigma == 0.0, 1.0, sigma)

    def _scale(mat: pd.DataFrame) -> np.ndarray:
        return (mat.to_numpy(dtype=float) - mu) / sigma

    X_train_s = _scale(X_train)
    X_val_s = _scale(X_val)
    X_test_s = _scale(X_test)

    def _to_sequences(Xs: np.ndarray, ys: np.ndarray, lookback: int) -> Tuple[np.ndarray, np.ndarray]:
        if len(Xs) <= lookback:
            return np.empty((0, lookback, Xs.shape[1])), np.empty((0,))
        X_seq = []
        y_seq = []
        for i in range(lookback, len(Xs)):
            X_seq.append(Xs[i - lookback : i, :])
            y_seq.append(ys[i])
        return np.asarray(X_seq), np.asarray(y_seq)

    y_train_np = y_train.to_numpy(dtype=float)
    y_val_np = y_val.to_numpy(dtype=float)
    y_test_np = y_test.to_numpy(dtype=float)

    Xtr_seq, ytr_seq = _to_sequences(X_train_s, y_train_np, lstm_lookback)
    Xva_seq, yva_seq = _to_sequences(X_val_s, y_val_np, lstm_lookback)
    Xte_seq, yte_seq = _to_sequences(X_test_s, y_test_np, lstm_lookback)

    if len(Xtr_seq) < 10 or len(Xte_seq) < 10:
        results["lstm"] = ModelResult(
            model_name="lstm",
            model=None,
            metrics={"rmse": float("nan"), "mae": float("nan"), "r2": float("nan")},
            top_features=[],
            y_pred=np.asarray([]),
            y_true=np.asarray([]),
        )
        return results

    tf.random.set_seed(random_seed)
    np.random.seed(random_seed)

    lstm = Sequential(
        [
            LSTM(64, input_shape=(lstm_lookback, X.shape[1])),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1),
        ]
    )
    lstm.compile(optimizer="adam", loss="mse")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    ]

    lstm.fit(
        Xtr_seq,
        ytr_seq,
        validation_data=(Xva_seq, yva_seq),
        epochs=200,
        batch_size=64,
        verbose=0,
        callbacks=callbacks,
    )

    pred_lstm = lstm.predict(Xte_seq, verbose=0).reshape(-1).astype(float)

    def _lstm_importance(model: Any, X_seq: np.ndarray, max_samples: int = 512) -> np.ndarray:
        Xs = X_seq[: min(len(X_seq), max_samples)].astype(np.float32)
        Xv = tf.Variable(Xs)
        with tf.GradientTape() as tape:
            yhat = model(Xv, training=False)
        grads = tape.gradient(yhat, Xv)  # (n, lookback, n_features)
        return tf.reduce_mean(tf.abs(grads), axis=(0, 1)).numpy().astype(float)

    imp_lstm = _lstm_importance(lstm, Xte_seq)
    top_idx = np.argsort(imp_lstm)[::-1][:10]
    top_features_lstm = [(X.columns[i], float(imp_lstm[i])) for i in top_idx]

    results["lstm"] = ModelResult(
        model_name="lstm",
        model=lstm,
        metrics=_metrics(yte_seq.astype(float), pred_lstm),
        top_features=top_features_lstm,
        y_pred=pred_lstm,
        y_true=yte_seq.astype(float),
    )

    return results


def run_models_by_ticker(
    df_with_feat: pd.DataFrame,
    *,
    train_fn,
    ticker_col: str = "ticker",
    date_col: str = "date",
    target_col: str = "close",
    drop_cols: tuple[str, ...] = ("open", "high", "low", "low", "volume", "close"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Trains models per ticker and returns:
      1) metrics_df: one row per (ticker, model) with metrics + top-10 features
      2) pred_df: long DF with original series + predicted vs actual for visualization
                (one row per test observation; LSTM aligned to sequence test targets)

    train_fn must be: train_fn(X, y, time_index=...) -> dict[str, ModelResult]
    where ModelResult has: metrics, top_features, y_pred, y_true
    """
    if ticker_col not in df_with_feat.columns:
        raise ValueError(f"Missing column '{ticker_col}'")
    if date_col not in df_with_feat.columns:
        raise ValueError(f"Missing column '{date_col}'")
    if target_col not in df_with_feat.columns:
        raise ValueError(f"Missing column '{target_col}'")

    df0 = df_with_feat.copy()
    df0[date_col] = pd.to_datetime(df0[date_col], errors="coerce")
    df0 = df0.sort_values([ticker_col, date_col], kind="mergesort").reset_index(drop=True)

    # feature columns = everything except base OHLCV + keys
    base = {ticker_col, date_col, "open", "high", "low", "close", "volume"}
    feat_cols = [c for c in df0.columns if c not in base]

    metrics_rows = []
    pred_rows = []

    for tkr, g in df0.groupby(ticker_col, sort=False):
        g = g.sort_values(date_col, kind="mergesort").reset_index(drop=True)

        # Build X/y/time for this ticker
        y = g[target_col]
        X = g[feat_cols]
        t = g[date_col]

        X = X.replace([np.inf, -np.inf], np.nan)
        y = y.replace([np.inf, -np.inf], np.nan)

        X = X.clip(lower=-1e6, upper=1e6)

        # Keep only finite rows 
        mask = np.isfinite(X.to_numpy()).all(axis=1) & np.isfinite(y.to_numpy())
        X = X.loc[mask].reset_index(drop=True)
        y = y.loc[mask].reset_index(drop=True)
        t = t.loc[mask].reset_index(drop=True)

        # Train
        res = train_fn(X, y, time_index=t)

        # Compute test window start index for non-LSTM models (last 20% of cleaned rows)
        # This is only for indexing / viz; train_fn itself drops NaNs.
        # We replicate the same cleaning logic here (dropna on X and y after ordering).
        tmp = pd.concat([X, y.rename("target"), t.rename("time")], axis=1).dropna(axis=0).reset_index(drop=True)
        n = len(tmp)
        if n < 50:
            continue

        n_train = int(n * 0.60)
        n_val = int(n * 0.20)
        test_start = n_train + n_val

        test_times = tmp.loc[test_start:, "time"].to_numpy()
        test_actual = tmp.loc[test_start:, "target"].to_numpy()

        for model_name, r in res.items():
            # --- metrics table (one row per ticker-model) ---
            top_feats = r.top_features[:10] if r.top_features else []
            top_feats_str = "; ".join([f"{k}:{v:.6g}" for k, v in top_feats])

            row = {"ticker": tkr, "model": model_name, **(r.metrics or {}), "top10_features": top_feats_str}
            metrics_rows.append(row)

            # --- predictions table (for viz) ---
            if r.y_pred is None or len(r.y_pred) == 0:
                continue

            if model_name == "lstm":
                # LSTM y_true/y_pred correspond to sequence targets inside the test segment.
                # Align to the tail of the test times by length.
                m = len(r.y_pred)
                times = test_times[-m:]
                actual = test_actual[-m:]
                pred = np.asarray(r.y_pred, dtype=float)
            else:
                times = test_times
                actual = test_actual
                pred = np.asarray(r.y_pred, dtype=float)

            pred_rows.append(
                pd.DataFrame(
                    {
                        "ticker": tkr,
                        "model": model_name,
                        "date": pd.to_datetime(times),
                        "y_true": actual.astype(float),
                        "y_pred": pred.astype(float),
                    }
                )
            )

    metrics_df = pd.DataFrame(metrics_rows)
    pred_df = pd.concat(pred_rows, axis=0, ignore_index=True) if pred_rows else pd.DataFrame(
        columns=["ticker", "model", "date", "y_true", "y_pred"]
    )

    # Add the original close series (useful for plotting context)
    original = df0[[ticker_col, date_col, target_col]].rename(
        columns={ticker_col: "ticker", date_col: "date", target_col: "close"}
    )
    pred_df = pred_df.merge(original, on=["ticker", "date"], how="left")

    # Clean ordering
    if not metrics_df.empty:
        metrics_df = metrics_df.sort_values(["ticker", "model"], kind="mergesort").reset_index(drop=True)

    if not pred_df.empty:
        pred_df = pred_df.sort_values(["ticker", "model", "date"], kind="mergesort").reset_index(drop=True)

    return metrics_df, pred_df
