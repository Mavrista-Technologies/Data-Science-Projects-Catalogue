# Project Report — Stock Market Prediction and Analytics

## 1. Abstract
Stock Market Prediction and Analytics is a major project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (FinTech AI track). Quantitative analytics suite using technical indicators (RSI, MACD, MAs) with ensemble regression.

## 2. Methodology
- **Model:** Gradient Boosting Regressor (`reg` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 500 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `open_price` | Open Price (INR) | `500 – 4000` |
| `ma_7` | 7-Day MA (INR) | `500 – 4000` |
| `ma_21` | 21-Day MA (INR) | `500 – 4000` |
| `volume_k` | Volume (k shares) | `120 – 3200` |
| `rsi_14` | RSI (14) | `18 – 86` |
| `macd_signal` | MACD Signal | `-15 – 15` |

## 4. Deployment & Verification
Runs locally on port `7015` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
