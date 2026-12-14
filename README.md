# Bitcoin Market Sentiment vs Trader Performance

Does market mood change how traders perform? This analysis joins **~89,000 Hyperliquid trades** with the daily **Bitcoin Fear & Greed Index** to see how profit, win rate, trade direction and fees change across sentiment regimes. It then trains models that predict whether a trade will be profitable.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-analysis-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white)

## Key findings

| Sentiment | Trades | Avg PnL | Median PnL | Win rate |
|---|---|---|---|---|
| Fear | 63,307 | $56.55 | $6.83 | **86.8%** |
| Neutral | 2,738 | $72.60 | $5.19 | 81.7% |
| Greed | 18,652 | **$78.99** | $7.01 | 85.2% |
| Extreme Greed | 4,298 | $52.73 | $10.72 | 79.3% |

- **Greed days have the highest average PnL; Fear days have the highest win rate.** Most trading happens on Fear days (71% of trades).
- **Extreme Greed is the weakest regime**: lowest average PnL and lowest win rate. Traders appear to overextend when the market is euphoric.
- **Fees matter**: net PnL after fees is noticeably lower in every regime, so maker (non-crossed) orders help.

## Predicting trade profitability

12 features (sentiment, Fear & Greed value, side, direction, coin, price, size, fee, time of day/week/month). 86% of trades are profitable, so the models are compared on AUC-ROC rather than accuracy.

| Model | Accuracy | AUC-ROC |
|---|---|---|
| Logistic regression | 85.9% | 0.580 |
| Gradient boosting | 87.1% | 0.838 |
| XGBoost | 90.4% | 0.922 |
| **Random forest** | **93.2%** | **0.953** |

Logistic regression barely beats the 86% "always profitable" baseline, which shows the signal is non-linear. The notebook also includes ROC curves, confusion matrices, feature importance and a grid search for XGBoost.

## What's in the notebook

1. Data cleaning: column normalisation, timestamp parsing, PnL outlier trimming (1st–99th percentile)
2. Merge of trades with daily sentiment
3. PnL, win rate, long vs short and fee impact by sentiment
4. 11 visualisations: cumulative PnL with sentiment-shaded background, coin × sentiment heatmap, Fear & Greed value vs daily PnL, correlation matrix and more
5. Classification models and tuning
6. Strategy recommendations

## Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
jupyter notebook bitcoin_sentiment_analysis.ipynb
```

Data files (not included): `historical_data.csv` (Hyperliquid trader history) and `fear_greed_index.csv`, placed next to the notebook.

## Tech stack

`pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `scikit-learn` · `XGBoost`
