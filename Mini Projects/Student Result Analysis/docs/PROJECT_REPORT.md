# Project Report — Student Result Analysis

## 1. Abstract
Student Result Analysis is a mini project-level Data Science & Analytics application built under the **Mavrista Technologies** final year project catalogue (EdTech track). Analyze exam marks, attendance correlation, grade distribution, and score estimation.

## 2. Methodology
- **Model:** Ridge Regression (`reg` task)
- **Dataset:** Reproducible synthetic dataset (`data/dataset.csv`, 320 rows) generated offline with NumPy.
- **Pipeline:** `StandardScaler` + scikit-learn estimator persisted via `joblib` (`ml/model.joblib`).
- **Evaluation:** Saved metrics (`ml/metrics.json`) and Matplotlib plots (`static/plots/overview.png`, `static/plots/evaluation.png`).

## 3. Feature Schema
| Feature | Label | Range |
|---|---|---|
| `study_hours` | Study Hours/Week | `2 – 35` |
| `attendance_pct` | Attendance (%) | `50 – 100` |
| `internal_marks` | Internal Marks (0-50) | `15 – 50` |
| `assignments_done` | Assignments Done (0-10) | `2 – 10` |
| `prev_gpa` | Prev Semester GPA | `4.5 – 9.8` |

## 4. Deployment & Verification
Runs locally on port `7002` via `run.bat` with zero cloud/CDN dependencies. Verified by `tests/test_app.py`.
