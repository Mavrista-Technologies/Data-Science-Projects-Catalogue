# Project Report — Sales Data Analysis

## 1. Abstract
Sales Data Analysis is a mini project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (Retail & Sales track). Exploratory sales analytics with trend visualization, KPI breakdown, and revenue estimation.

## 2. Methodology
- **Model:** Ridge Regression (`reg` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 360 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `units_sold` | Units Sold | `5 – 120` |
| `unit_price` | Unit Price (INR) | `150 – 2500` |
| `discount_pct` | Discount (%) | `0 – 35` |
| `ad_spend` | Ad Spend (INR) | `500 – 15000` |
| `month_idx` | Month (1-12) | `1 – 12` |

## 4. Deployment & Verification
Runs locally on port `7001` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
