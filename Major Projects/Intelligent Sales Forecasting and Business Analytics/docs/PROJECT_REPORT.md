# Project Report — Intelligent Sales Forecasting and Business Analytics

## 1. Abstract
Intelligent Sales Forecasting and Business Analytics is a major project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (Retail & Sales track). Multi-model sales forecasting engine comparing Gradient Boosting and Random Forest with BI KPIs.

## 2. Methodology
- **Model:** Gradient Boosting Regressor (`reg` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 500 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `units_sold` | Units Sold | `10 – 250` |
| `unit_price` | Unit Price (INR) | `200 – 3500` |
| `discount_pct` | Discount (%) | `0 – 35` |
| `ad_spend` | Marketing Spend (INR) | `1000 – 30000` |
| `seasonality_idx` | Seasonality Index | `0.7 – 1.5` |
| `rep_experience` | Sales Rep Exp (Yrs) | `1 – 12` |

## 4. Deployment & Verification
Runs locally on port `7011` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
