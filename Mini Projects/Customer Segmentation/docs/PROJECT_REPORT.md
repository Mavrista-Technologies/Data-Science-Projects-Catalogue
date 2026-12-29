# Project Report — Customer Segmentation

## 1. Abstract
Customer Segmentation is a mini project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (Marketing track). RFM-style K-Means customer clustering to identify VIP, loyal, and at-risk buyers.

## 2. Methodology
- **Model:** K-Means Clustering (k=4) (`cluster` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 300 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `age` | Customer Age | `18 – 70` |
| `annual_income_k` | Annual Income (k INR) | `150 – 1800` |
| `spending_score` | Spending Score (1-100) | `1 – 100` |
| `orders_per_yr` | Orders / Year | `1 – 48` |

## 4. Deployment & Verification
Runs locally on port `7004` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
