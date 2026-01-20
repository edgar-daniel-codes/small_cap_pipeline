

# Test Report 

## Data Quality Issues 

# Any problems found with the data?

Yes, some tickers present significant jumps in closing prices, nevertheless, they were passed because it was more of a rare event that a data problem. Also, there were multiple instances of Null, infinity or Not a number values for some features.  

# How did you handle them?

While jumps where left untouch, the missing/not valid values in features where tactically removed from training sets alongside the other columns for that particular row. 

# Which stocks had cleanest data?
In general, I would say that the ones with the longest trading history and the biggest market capitalization. 

## Feature Engineering Decisions 

### Which features did you create and why?

roc_20: captures medium-horizon trend continuation/reversal by measuring the magnitude and direction of recent price change.
trend_accel_20: measures whether momentum is strengthening or fading (trend “acceleration”), which often precedes breakouts or mean-reversion.
kaufman_er_20: quantifies trend efficiency vs noise to adapt expectations—high ER favors trend-following, low ER favors choppy/mean-reverting regimes.
range_mom_20: uses high–low range dynamics to detect directional pressure and persistence not always visible in close-to-close returns.
atr20_norm: normalizes volatility (ATR) to price to scale risk/expected move, improving comparability across tickers and regimes.
vol_ratio_std10_std30: detects volatility regime shifts (short vs long horizon), which strongly modulate predictability and strategy performance.
range_vol: captures intraperiod dispersion/uncertainty (range-based vol), often more robust to microstructure noise than close-only vol.
vol_surge: flags abnormal participation/liquidity events that frequently accompany information arrivals and trend continuation.
vol_price_confirm: checks whether price moves are “real” via volume confirmation, filtering weak signals from low-participation noise.
vol_trend_5_20: compares short vs medium volume trend to identify accumulation/distribution that can lead price.
sector_rel_mom_20: measures relative strength vs sector to capture cross-sectional leadership/rotation effects that drive excess returns.

### Which features were most predictive?

For most of the models tested across multiple tickers, ATR(20) was one of the most frequent in terms of significant variables at each level. 

### Any features you tried that didn’t work?

Simple rolling averages, they were to correlated and overfitted the models. 


## Model Results 

### Which model performed best?
In general, simple linear regression with engineered features show a better prediction results that XGBoost or LSTM models. 

### Test set performance (be honest!)
A more detailed study over the whole collection of models would be needed. 

### Would this be profitable? (considering 0.1% transaction costs)
As per the current performance from most of the models, no. 

## Next Steps 

### What would you do with more time?
Model decisions: A more proper model evaluation and iteration to maximize performance and profitability. 

### What additional data would be valuable?
 Macro-economic data, important events timestamps, news, sentiment analysis , corporate actions, etc. 

### What are the main risks/limitations?

Data access and processing velocity for both ingestion and training. 

## Deployment 

### How would you deploy this as a daily pipeline?

By automating the workflow using orchestration tools such as docker instances, sagemaker pipelines or AirFlow DAGs for running each pipeline code component while maintaining and monitoring quality. 

### How would you monitor for data quality issues?

By logging breaks in the data pipeline and by generating logs and report in each stage with execution and quality details. 

### How would you handle model degradation?

By automating the model monitoring and evaluation in a productive stage, defining risk thresholds and reactive KPIs to ensure imediate correction/re-training for model drifts in production in real time / daily basis. 



# Aditional Notes 

The stocks selected for this exercise where based on Yahoo's top ten Small Caps sorted by market cap consulted on the [Official Site](https://finance.yahoo.com/markets/stocks/small-cap-stocks/?start=0&count=25), being:

    - EQBK
    - MSEX
    - CRTO
    - VTYX
    - FMBH
    - JBI
    - ETW
    - BTZ
    - LOT
    - BKSY
  
The logic was, in HFT we are interested in huge volumes of sell/buy transactions, hence is natural to think as good candidates securities with and high capitalization and high volume. 






