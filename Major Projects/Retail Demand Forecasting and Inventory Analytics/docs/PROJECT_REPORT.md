# Project Report — Retail Demand Forecasting and Inventory Analytics

## 1. Abstract
Retail Demand Forecasting and Inventory Analytics is a major project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (Supply Chain AI track). Demand forecasting and safety-stock analytics engine combining seasonality, promos, and lead times.

## 2. Methodology
- **Model:** Gradient Boosting Regressor (`reg` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 520 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `footfall` | Store Footfall | `60 – 1200` |
| `unit_price` | Unit Price (INR) | `80 – 2400` |
| `promo_lift` | Promo Active (0/1) | `0 – 1` |
| `seasonality_idx` | Seasonality Index | `0.6 – 1.6` |
| `lead_time_days` | Supplier Lead (Days) | `1 – 21` |
| `is_weekend` | Weekend (0/1) | `0 – 1` |

## 4. Deployment & Verification
Runs locally on port `7018` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
