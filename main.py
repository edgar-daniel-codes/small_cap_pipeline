


### Needed libraries 

import pandas as pd
import datetime as dt 
import numpy as np

import logging
from pathlib import Path

import src.etl_ticker_extraction as etl_te
import src.etl_data_quality as etl_qa
import src.etl_features as etl_ft 
import src.model_train as mt

import yfinance as yf


import matplotlib.pyplot as plt


### Parameters 

SELECTED_TICKERS = ['EQBK', 'MSEX', 'CRTO', 'VTYX', 'FMBH', 'JBI', 'ETW', 'BTZ', 'LOT', 'BKSY']

START_DATE = "2023-01-01"
END_DATE = pd.to_datetime(dt.datetime.today()).strftime("%Y-%m-%d")

OUTPUT_DIR = "./data/"



# Extract ticker data 
df = etl_te.download_stock_data(
    SELECTED_TICKERS,
    START_DATE,
    END_DATE
    )

# Create a quality report
ok, report = etl_qa._is_reasonable_ohlcv(df, return_report=True)

# Interpolate missing values
filled_df = etl_qa.fill_missing_tradeable_days_linear(
    df, 
    START_DATE,
    END_DATE
)

# Save reports 
out_dir = Path(OUTPUT_DIR)  # assume provided
out_dir.mkdir(parents=True, exist_ok=True)

qa_report_path = out_dir / "ohlcv_quality_report.parquet"
filled_path = out_dir / "ohlcv_filled.parquet"

report.to_parquet(qa_report_path, index=False)
filled_df.to_parquet(filled_path, index=False)

# Data 
df_with_feat =  etl_ft.engineer_ohlcv_features(filled_df).dropna()



def engineer_fn(d: pd.DataFrame) -> pd.DataFrame:
    return etl_ft.engineer_ohlcv_features(d, ticker_col="ticker", date_col="date")


etl_ft.test_no_leakage(engineer_fn, df, 
                       ticker_col="ticker", date_col="date"
                       )

print("PASS: no-leakage invariance test succeeded.")


### Model Training 

def train_fn(X, y, time_index):
    return mt.train_model(X, y, time_index=time_index)

metrics_df, pred_df = mt.run_models_by_ticker(
    df_with_feat.dropna(),
    train_fn=train_fn,
    ticker_col="ticker",
    date_col="date",
    target_col="close",
)

### Save the results 
metrics_df.to_csv(OUTPUT_DIR + "model_metrics.csv", index = False)
pred_df.to_csv(OUTPUT_DIR + "prediction_metrics.csv", index = False)

