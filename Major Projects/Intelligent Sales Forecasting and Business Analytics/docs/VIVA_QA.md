# Viva Q&A — Intelligent Sales Forecasting and Business Analytics

**Q1. Why is `StandardScaler` inside a scikit-learn `Pipeline`?**
A: To prevent data leakage by fitting scaling parameters strictly on training data and applying the exact same transform at inference time.

**Q2. Why does this project use a synthetic CSV dataset?**
A: So the entire project trains, plots, and serves 100% offline with zero broken external dataset links during exams or demos.

**Q3. Which algorithm powers predictions?**
A: **Gradient Boosting Regressor**, saved with `joblib` to `ml/model.joblib` and loaded dynamically by Flask.

**Q4. How is correctness verified?**
A: Run `test.bat` (executes `tests/test_app.py`) to verify UI rendering, `/api/health`, `/api/summary`, `/api/data`, `/api/predict`, and CSV export.
