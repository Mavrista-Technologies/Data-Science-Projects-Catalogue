# Project Report — Employee Attrition Analysis

## 1. Abstract
Employee Attrition Analysis is a mini project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (HR Analytics track). Identify drivers of employee turnover with satisfaction analytics and risk classification.

## 2. Methodology
- **Model:** Logistic Regression (`clf` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 360 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `tenure_yrs` | Tenure (Years) | `0.5 – 15` |
| `monthly_salary_k` | Salary (k INR) | `25 – 220` |
| `satisfaction` | Satisfaction (1-10) | `1 – 10` |
| `overtime_hrs` | Overtime Hrs/Mo | `0 – 45` |
| `distance_km` | Commute (km) | `1 – 45` |

## 4. Deployment & Verification
Runs locally on port `7007` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
