# Project Report — Employee Retention Prediction System

## 1. Abstract
Employee Retention Prediction System is a major project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (HR Tech AI track). Enterprise HR retention engine ranking churn probability with ROC-AUC evaluation and feature insights.

## 2. Methodology
- **Model:** Random Forest Classifier (`clf` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 500 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `tenure_yrs` | Tenure (Years) | `0.5 – 18` |
| `monthly_salary_k` | Monthly CTC (k INR) | `30 – 260` |
| `satisfaction` | Satisfaction (1-10) | `1 – 10` |
| `overtime_hrs` | Overtime Hrs/Mo | `0 – 50` |
| `promo_gap_yrs` | Years Since Promo | `0 – 8` |
| `distance_km` | Commute (km) | `1 – 50` |

## 4. Deployment & Verification
Runs locally on port `7017` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
