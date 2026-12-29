# Project Report — E-Commerce Business Intelligence Platform

## 1. Abstract
E-Commerce Business Intelligence Platform is a major project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (E-Commerce BI track). Full BI analytics platform modeling net order margin, return drag, ad ROI, and fulfillment speed.

## 2. Methodology
- **Model:** Random Forest Regressor (`reg` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 520 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `items_in_cart` | Items in Cart | `1 – 14` |
| `avg_item_price` | Avg Item Price (INR) | `250 – 4500` |
| `discount_pct` | Discount (%) | `0 – 45` |
| `ad_cac_inr` | Acquisition Cost (INR) | `50 – 800` |
| `return_prob_pct` | Return Rate (%) | `0 – 35` |
| `customer_rating` | Avg Rating (1-5) | `2.5 – 5.0` |

## 4. Deployment & Verification
Runs locally on port `7016` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
