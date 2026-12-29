# Project Report — Retail Store Analysis

## 1. Abstract
Retail Store Analysis is a mini project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (Retail track). Store footfall, basket size, promotion lift, and daily sales analytics dashboard.

## 2. Methodology
- **Model:** Ridge Regression (`reg` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 340 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `footfall` | Daily Footfall | `50 – 900` |
| `avg_basket_inr` | Avg Basket (INR) | `250 – 2200` |
| `promo_active` | Promo Active (0/1) | `0 – 1` |
| `staff_count` | Staff On Shift | `4 – 24` |
| `is_weekend` | Weekend (0/1) | `0 – 1` |

## 4. Deployment & Verification
Runs locally on port `7008` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
