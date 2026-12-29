# Project Report — Weather Data Analysis

## 1. Abstract
Weather Data Analysis is a mini project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (Climate track). Historical weather trends, humidity/pressure correlations, and daily temperature estimation.

## 2. Methodology
- **Model:** Linear Regression (`reg` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 365 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `humidity_pct` | Humidity (%) | `20 – 98` |
| `pressure_hpa` | Pressure (hPa) | `990 – 1030` |
| `wind_kmph` | Wind Speed (km/h) | `2 – 42` |
| `cloud_cover` | Cloud Cover (%) | `0 – 100` |
| `month_idx` | Month (1-12) | `1 – 12` |

## 4. Deployment & Verification
Runs locally on port `7003` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
