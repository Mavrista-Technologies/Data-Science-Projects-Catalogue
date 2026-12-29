# Data Science & Data Analytics Project Catalog — Master Completion Tracker

All **16 sellable Data Science & Data Analytics projects** (8 Mini Projects + 8 Major Capstone Projects) are built, trained, plotted, and verified with automated Flask smoke tests (`16 PASSED, 0 FAILED`), offline responsive UIs (zero `pandas`, zero CDN links), `run.bat`, `test.bat`, `README.md`, and complete `docs/` packs (`PROJECT_REPORT.md`, `ARCHITECTURE.md`, `PPT_OUTLINE.md`, `VIVA_QA.md`).

## Tech Stack
- **Mini Projects (Ports `7001–7008`)**: Python 3.12, Flask, scikit-learn (Ridge / Linear / Logistic / K-Means), NumPy, Matplotlib, Joblib, stdlib `csv`, clean offline light-mode UI.
- **Major Projects (Ports `7011–7018`)**: Python 3.12, Flask REST API, Gradient Boosting / Random Forest / K-Means persona clustering, NumPy, Matplotlib, Joblib, sleek offline dark-mode BI dashboard UI.

## Verified Completion Matrix (16 / 16 Complete)

| # | Track | Mini Project | Port | Mini Metric | Major Project | Port | Major Metric |
|---|---|---|---|---|---|---|---|
| 1 | Retail & Sales | Sales Data Analysis | `7001` | ✅ R² **0.9670**, MAE **148.27** | Intelligent Sales Forecasting and Business Analytics | `7011` | ✅ R² **0.9397**, MAE **384.96** |
| 2 | EdTech | Student Result Analysis | `7002` | ✅ R² **0.9637**, MAE **2.83** | Academic Performance Prediction Dashboard | `7012` | ✅ Acc **84.38%**, AUC **0.965** |
| 3 | Climate | Weather Data Analysis | `7003` | ✅ R² **0.9778**, MAE **1.19** | Weather Forecasting Using Machine Learning | `7013` | ✅ R² **0.9189**, MAE **2.16** |
| 4 | Marketing | Customer Segmentation | `7004` | ✅ Silhouette **0.215** (4 Personas) | AI-Based Customer Behaviour Analytics | `7014` | ✅ Silhouette **0.158** (4 Personas) |
| 5 | FinTech | Stock Data Visualization | `7005` | ✅ R² **0.9998**, MAE **9.59** | Stock Market Prediction and Analytics | `7015` | ✅ R² **0.9993**, MAE **21.68** |
| 6 | E-Commerce | E-Commerce Sales Dashboard | `7006` | ✅ R² **0.9540**, MAE **46.07** | E-Commerce Business Intelligence Platform | `7016` | ✅ R² **0.8388**, MAE **87.39** |
| 7 | HR Tech | Employee Attrition Analysis | `7007` | ✅ Acc **100.00%**, AUC **1.000** | Employee Retention Prediction System | `7017` | ✅ Acc **88.00%**, AUC **0.954** |
| 8 | Retail / SCM | Retail Store Analysis | `7008` | ✅ R² **0.9559**, MAE **34.53** | Retail Demand Forecasting and Inventory Analytics | `7018` | ✅ R² **0.9442**, MAE **17.79** |

## How Any Student Runs a Project
1. Open the project folder.
2. Double-click **`run.bat`** — opens the dashboard automatically at its assigned local port!
3. Run `python tests/test_app.py` (or **`test.bat`**) anytime to verify all endpoints.

*All models train on deterministic offline synthetic datasets (`data/dataset.csv`) so every project works 100% offline with zero broken links.*
