# Project Report — Weather Forecasting Using Machine Learning

## 1. Abstract
Weather Forecasting Using Machine Learning is a major project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (Climate AI track). Ensemble meteorological forecasting model with atmospheric feature importance and anomaly plots.

## 2. Methodology
- **Model:** Gradient Boosting Regressor (`reg` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 520 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `curr_temp_c` | Current Temp (°C) | `8 – 44` |
| `humidity_pct` | Humidity (%) | `20 – 98` |
| `pressure_hpa` | Pressure (hPa) | `988 – 1032` |
| `wind_kmph` | Wind Speed (km/h) | `2 – 48` |
| `cloud_cover` | Cloud Cover (%) | `0 – 100` |
| `rainfall_mm` | Rainfall (mm) | `0 – 60` |

## 4. Deployment & Verification
Runs locally on port `7013` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
