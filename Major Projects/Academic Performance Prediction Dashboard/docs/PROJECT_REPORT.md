# Project Report — Academic Performance Prediction Dashboard

## 1. Abstract
Academic Performance Prediction Dashboard is a major project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (EdTech track). Predictive early-warning dashboard detecting at-risk students with ensemble ML benchmarks.

## 2. Methodology
- **Model:** Random Forest Classifier (`clf` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 480 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `study_hours` | Study Hours/Week | `2 – 35` |
| `attendance_pct` | Attendance (%) | `45 – 100` |
| `internal_marks` | Internal Marks (0-50) | `10 – 50` |
| `lms_logins` | LMS Logins/Month | `2 – 60` |
| `assignments_done` | Assignments (0-10) | `1 – 10` |
| `prev_gpa` | Prev GPA (0-10) | `4.0 – 9.9` |

## 4. Deployment & Verification
Runs locally on port `7012` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
