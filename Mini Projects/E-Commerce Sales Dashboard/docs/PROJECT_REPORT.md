# Project Report — E-Commerce Sales Dashboard

## 1. Abstract
E-Commerce Sales Dashboard is a mini project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (E-Commerce track). Interactive e-commerce KPI dashboard covering cart size, discounts, ratings, and order value.

## 2. Methodology
- **Model:** Ridge Regression (`reg` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 350 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `items_in_cart` | Items in Cart | `1 – 12` |
| `avg_item_price` | Avg Item Price (INR) | `200 – 4000` |
| `discount_pct` | Discount (%) | `0 – 40` |
| `customer_rating` | Rating (1-5) | `2.5 – 5.0` |
| `shipping_days` | Shipping Days | `1 – 10` |

## 4. Deployment & Verification
Runs locally on port `7006` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
