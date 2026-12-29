# Project Report — Stock Data Visualization

## 1. Abstract
Stock Data Visualization is a mini project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (FinTech track). Time-series price trends, moving averages, volume charts, and short-horizon price estimate.

## 2. Methodology
- **Model:** Ridge Regression (`reg` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 320 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `open_price` | Open Price (INR) | `500 – 3500` |
| `ma_7` | 7-Day MA (INR) | `500 – 3500` |
| `ma_21` | 21-Day MA (INR) | `500 – 3500` |
| `volume_k` | Volume (k shares) | `100 – 2500` |
| `rsi_14` | RSI (14) | `20 – 85` |

## 4. Deployment & Verification
Runs locally on port `7005` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
