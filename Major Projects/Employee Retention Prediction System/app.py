"""Flask Analytics Dashboard API for Employee Retention Prediction System (Port 7017)."""
import csv, json, pathlib
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request, Response

BASE = pathlib.Path(__file__).resolve().parent
DATA_CSV = BASE / "data" / "dataset.csv"
MODEL_PATH = BASE / "ml" / "model.joblib"
METRICS_PATH = BASE / "ml" / "metrics.json"
FEATURES = [["tenure_yrs", "Tenure (Years)", 0.5, 18, 4.0], ["monthly_salary_k", "Monthly CTC (k INR)", 30, 260, 88], ["satisfaction", "Satisfaction (1-10)", 1, 10, 6.5], ["overtime_hrs", "Overtime Hrs/Mo", 0, 50, 14], ["promo_gap_yrs", "Years Since Promo", 0, 8, 2.5], ["distance_km", "Commute (km)", 1, 50, 16]]
TASK = "clf"
PERSONA_LABELS = ["High-Value VIP", "Steady Loyal", "Price-Sensitive", "At-Risk / Dormant"]

app = Flask(__name__, template_folder="templates", static_folder="static")

def load_artifacts():
    model = joblib.load(MODEL_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return model, metrics

def read_rows(limit=25):
    rows = []
    with DATA_CSV.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if limit and i >= limit:
                break
            rows.append(row)
    return rows

@app.route("/")
def index():
    _, metrics = load_artifacts()
    return render_template("index.html", metrics=metrics, features=FEATURES)

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "project": "Employee Retention Prediction System", "tier": "Major Projects", "port": 7017})

@app.route("/api/summary")
def summary():
    _, metrics = load_artifacts()
    return jsonify(metrics)

@app.route("/api/data")
def data_preview():
    limit = int(request.args.get("limit", 20))
    return jsonify({"rows": read_rows(limit=min(limit, 100))})

@app.route("/api/export")
def export_csv():
    content = DATA_CSV.read_text(encoding="utf-8")
    return Response(content, mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=retention_major_data.csv"})

@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    vals = []
    for name, _, lo, hi, default in FEATURES:
        try:
            vals.append(float(payload.get(name, default)))
        except (TypeError, ValueError):
            vals.append(float(default))
    X_in = np.array([vals], dtype=float)
    model, _ = load_artifacts()
    if TASK == "reg":
        pred = float(model.predict(X_in)[0])
        return jsonify({"prediction": round(pred, 2), "label": "Churn Prediction", "display": f"{pred:,.2f}"})
    elif TASK == "clf":
        prob = float(model.predict_proba(X_in)[0][1])
        cls = int(prob >= 0.5)
        label = "High Risk" if cls == 1 else "Low Risk / Healthy"
        return jsonify({"prediction": cls, "probability": round(prob, 4), "label": label, "display": f"{label} ({prob*100:.1f}%)"})
    else:
        cid = int(model.predict(X_in)[0])
        name = PERSONA_LABELS[cid % len(PERSONA_LABELS)]
        return jsonify({"cluster": cid, "label": name, "display": f"Cluster {cid} — {name}"})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=7017, debug=False)
