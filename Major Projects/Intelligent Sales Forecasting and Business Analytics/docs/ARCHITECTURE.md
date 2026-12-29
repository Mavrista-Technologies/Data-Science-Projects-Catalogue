# Architecture — Intelligent Sales Forecasting and Business Analytics

```
data/dataset.csv -> ml/train.py -> ml/model.joblib + ml/metrics.json + static/plots/*.png
                                                |
Browser (Offline HTML/CSS/JS) <---> app.py (Flask, Port 7011)
```
- **Training Pipeline (`ml/train.py`)**: Deterministic data generation, train/test split, scaling, model training, evaluation charts.
- **Serving Layer (`app.py`)**: REST API (`/api/health`, `/api/summary`, `/api/data`, `/api/predict`, `/api/export`).
- **Testing (`tests/test_app.py`)**: Automated Flask test-client verification.
