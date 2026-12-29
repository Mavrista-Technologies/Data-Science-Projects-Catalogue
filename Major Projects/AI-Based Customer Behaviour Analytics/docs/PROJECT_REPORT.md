# Project Report — AI-Based Customer Behaviour Analytics

## 1. Abstract
AI-Based Customer Behaviour Analytics is a major project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (Marketing AI track). AI customer persona discovery combining K-Means segmentation, churn hints, and LTV analytics.

## 2. Methodology
- **Model:** K-Means Persona Clustering (k=4) (`cluster` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 460 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `recency_days` | Days Since Last Order | `1 – 180` |
| `frequency` | Orders / Year | `1 – 60` |
| `monetary_k` | Annual Spend (k INR) | `5 – 250` |
| `session_min` | Avg Session (min) | `1 – 30` |
| `support_tickets` | Support Tickets | `0 – 12` |

## 4. Deployment & Verification
Runs locally on port `7014` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
