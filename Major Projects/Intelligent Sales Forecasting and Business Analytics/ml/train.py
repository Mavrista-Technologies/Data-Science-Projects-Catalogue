"""Offline synthetic data generator, trainer & Matplotlib evaluator for Intelligent Sales Forecasting and Business Analytics."""
import csv, json, pathlib
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

BASE = pathlib.Path(__file__).resolve().parent.parent
DATA_CSV = BASE / "data" / "dataset.csv"
MODEL_PATH = BASE / "ml" / "model.joblib"
METRICS_PATH = BASE / "ml" / "metrics.json"
PLOTS_DIR = BASE / "static" / "plots"

FEATURES = [["units_sold", "Units Sold", 10, 250, 95], ["unit_price", "Unit Price (INR)", 200, 3500, 1200], ["discount_pct", "Discount (%)", 0, 35, 8], ["ad_spend", "Marketing Spend (INR)", 1000, 30000, 12000], ["seasonality_idx", "Seasonality Index", 0.7, 1.5, 1.15], ["rep_experience", "Sales Rep Exp (Yrs)", 1, 12, 5]]
TARGET = "forecast_revenue"
TASK = "reg"
SEED = 7011

def generate_dataset(n=500):
    rng = np.random.default_rng(SEED)
    cols = []
    for name, _, lo, hi, _ in FEATURES:
        if lo == 0 and hi == 1:
            cols.append(rng.integers(0, 2, size=n).astype(float))
        else:
            cols.append(np.round(rng.uniform(lo, hi, size=n), 2))
    X = np.column_stack(cols)
    weights = np.array([1.2 if i % 2 == 0 else -0.65 for i in range(len(FEATURES))], dtype=float)
    z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
    signal = z @ weights

    if TASK == "reg":
        scale = float(np.mean([hi for _, _, _, hi, _ in FEATURES])) * 0.45 + 15.0
        if "temperature" in TARGET or "temp" in TARGET:
            y = np.clip(27.0 + signal * 4.2 + rng.normal(0, 1.4, n), 6, 46)
        elif "score" in TARGET:
            y = np.clip(68.0 + signal * 9.0 + rng.normal(0, 3.0, n), 25, 100)
        elif "close" in TARGET:
            y = np.clip(X[:, 0] * 1.01 + signal * 18.0 + rng.normal(0, 12.0, n), 200, 4800)
        elif "demand" in TARGET:
            y = np.clip(180.0 + signal * 42.0 + rng.normal(0, 14.0, n), 20, 600)
        else:
            y = np.clip(scale + signal * (scale * 0.35) + rng.normal(0, scale * 0.08, n), 50, None)
        y = np.round(y, 2)
    elif TASK == "clf":
        probs = 1.0 / (1.0 + np.exp(-signal * 1.35))
        y = (probs + rng.normal(0, 0.08, n) >= 0.5).astype(int)
    else:
        y = np.zeros(n, dtype=int)

    DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    with DATA_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([f[0] for f in FEATURES] + [TARGET])
        for i in range(n):
            w.writerow([float(X[i, j]) for j in range(len(FEATURES))] + [float(y[i]) if TASK == "reg" else int(y[i])])
    return X, y

def train():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    X, y = generate_dataset()
    feat_names = [f[0] for f in FEATURES]
    metrics = {
        "project": "Intelligent Sales Forecasting and Business Analytics",
        "tier": "Major Projects",
        "track": "Retail & Sales",
        "task": TASK,
        "model": "Gradient Boosting Regressor",
        "rows": int(len(X)),
        "features": feat_names,
    }

    dark = "Major Projects" == "Major Projects"
    plt.rcParams.update({
        "figure.facecolor": "#111827" if dark else "#ffffff",
        "axes.facecolor": "#0b1120" if dark else "#f8fafc",
        "text.color": "#f8fafc" if dark else "#0f172a",
        "axes.labelcolor": "#cbd5e1" if dark else "#334155",
        "xtick.color": "#94a3b8" if dark else "#475569",
        "ytick.color": "#94a3b8" if dark else "#475569",
    })

    if TASK == "reg":
        from sklearn.linear_model import Ridge, LinearRegression
        from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
        from sklearn.metrics import r2_score, mean_absolute_error
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
        if "Gradient" in "Gradient Boosting Regressor":
            est = GradientBoostingRegressor(random_state=SEED)
        elif "Random Forest" in "Gradient Boosting Regressor":
            est = RandomForestRegressor(n_estimators=120, random_state=SEED)
        elif "Linear" in "Gradient Boosting Regressor":
            est = LinearRegression()
        else:
            est = Ridge(alpha=1.0)
        pipe = Pipeline([("scaler", StandardScaler()), ("model", est)])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        r2 = float(r2_score(y_te, pred))
        mae = float(mean_absolute_error(y_te, pred))
        metrics.update({"r2": round(r2, 4), "mae": round(mae, 2), "primary_metric": f"R² {r2:.4f}", "secondary_metric": f"MAE {mae:.2f}"})

        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        ax.scatter(y_te, pred, alpha=0.72, color="#3b82f6", edgecolors="none", s=26)
        lo, hi = min(y_te.min(), pred.min()), max(y_te.max(), pred.max())
        ax.plot([lo, hi], [lo, hi], "--", color="#94a3b8", linewidth=1.2)
        ax.set_title("Actual vs Predicted — Forecast Revenue (INR)")
        ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
        fig.tight_layout(); fig.savefig(PLOTS_DIR / "evaluation.png", dpi=110); plt.close(fig)

    elif TASK == "clf":
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
        est = RandomForestClassifier(n_estimators=120, random_state=SEED) if "Random Forest" in "Gradient Boosting Regressor" else LogisticRegression(max_iter=500)
        pipe = Pipeline([("scaler", StandardScaler()), ("model", est)])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        prob = pipe.predict_proba(X_te)[:, 1]
        acc = float(accuracy_score(y_te, pred))
        f1 = float(f1_score(y_te, pred))
        auc = float(roc_auc_score(y_te, prob))
        metrics.update({"accuracy": round(acc, 4), "f1": round(f1, 4), "roc_auc": round(auc, 4), "primary_metric": f"Acc {acc*100:.2f}%", "secondary_metric": f"AUC {auc:.3f}"})

        cm = confusion_matrix(y_te, pred)
        fig, ax = plt.subplots(figsize=(5.4, 3.6))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", color="#0f172a" if v > cm.max()/2 else "#334155", fontsize=14, fontweight="bold")
        ax.set_title("Confusion Matrix — Forecast Revenue (INR)")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        fig.tight_layout(); fig.savefig(PLOTS_DIR / "evaluation.png", dpi=110); plt.close(fig)

    else:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        km = KMeans(n_clusters=4, n_init=10, random_state=SEED)
        labels = km.fit_predict(Xs)
        sil = float(silhouette_score(Xs, labels))
        pipe = Pipeline([("scaler", scaler), ("model", km)])
        counts = {f"Cluster {k}": int((labels == k).sum()) for k in range(4)}
        metrics.update({"silhouette": round(sil, 4), "clusters": counts, "primary_metric": f"Silhouette {sil:.3f}", "secondary_metric": "4 Personas"})

        # Write cluster labels back into dataset CSV
        with DATA_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(feat_names + [TARGET])
            for i in range(len(X)):
                w.writerow([float(X[i, j]) for j in range(len(FEATURES))] + [int(labels[i])])

        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        sc = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=24, alpha=0.8)
        ax.set_title("Customer Segments (2D Projection)")
        ax.set_xlabel(FEATURES[0][1]); ax.set_ylabel(FEATURES[1][1])
        fig.colorbar(sc, ax=ax, label="Cluster")
        fig.tight_layout(); fig.savefig(PLOTS_DIR / "evaluation.png", dpi=110); plt.close(fig)

    # Overview distribution chart
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.hist(X[:, 0], bins=22, color="#3b82f6", alpha=0.82, edgecolor="none")
    ax.set_title(f"Distribution: {FEATURES[0][1]}")
    ax.set_xlabel(FEATURES[0][1]); ax.set_ylabel("Count")
    fig.tight_layout(); fig.savefig(PLOTS_DIR / "overview.png", dpi=110); plt.close(fig)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"TRAINED: Intelligent Sales Forecasting and Business Analytics -> {metrics['primary_metric']} | {metrics['secondary_metric']}")

if __name__ == "__main__":
    train()
