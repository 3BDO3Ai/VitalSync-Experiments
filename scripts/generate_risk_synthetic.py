"""
Regenerate the synthetic sensitivity-analysis set for VitalSync risk prediction.

Usage:
    python generate_risk_synthetic.py

Requires:
    - cStick.csv (or set CSV_PATH)
    - packages: numpy, pandas, scikit-learn, xgboost

Output:
    risk_synthetic_preds.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb

# ---------- config ----------
CSV_PATH = Path("cStick.csv")          # change if needed
FEATURE_COLS = ["HRV", "Sugar level", "SpO2"]
N_PER_CLASS = 400
NOISE_SCALE = 1.8
SEED = 99
OUT_PATH = Path("risk_synthetic_preds.csv")

# ---------- load real data ----------
df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip()
X = df[FEATURE_COLS].values.astype(np.float32)
y = df["Decision"].values.astype(int)

print("Real data:", X.shape, "class counts:", np.bincount(y))

# ---------- fit final model on full data ----------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = xgb.XGBClassifier(
    n_estimators=300, max_depth=5, learning_rate=0.08,
    subsample=0.85, colsample_bytree=0.85,
    objective="multi:softprob", num_class=3,
    random_state=42, n_jobs=-1, eval_metric="mlogloss"
)
model.fit(X_scaled, y)

# ---------- class-conditional statistics ----------
stats = {}
for c in [0, 1, 2]:
    mask = y == c
    stats[c] = {
        "mean": X[mask].mean(axis=0),
        "std": X[mask].std(axis=0),
    }
    print(f"Class {c} mean={stats[c]['mean'].round(2)}  std={stats[c]['std'].round(2)}")

# ---------- generate synthetic samples ----------
rng = np.random.default_rng(SEED)
Xs, ys = [], []
for c in [0, 1, 2]:
    samples = rng.normal(
        loc=stats[c]["mean"],
        scale=stats[c]["std"] * NOISE_SCALE,
        size=(N_PER_CLASS, X.shape[1]),
    ).astype(np.float32)
    # clip to plausible ranges
    samples[:, 0] = np.clip(samples[:, 0], 40, 140)   # HRV
    samples[:, 1] = np.clip(samples[:, 1], 5, 200)    # Sugar
    samples[:, 2] = np.clip(samples[:, 2], 55, 100)   # SpO2
    Xs.append(samples)
    ys.append(np.full(N_PER_CLASS, c))

X_syn = np.vstack(Xs)
y_syn = np.concatenate(ys)
print("Synthetic set:", X_syn.shape, "class counts:", np.bincount(y_syn))

# ---------- evaluate ----------
pred = model.predict(scaler.transform(X_syn))
acc = accuracy_score(y_syn, pred)
print(f"\nAccuracy on synthetic data: {acc*100:.2f}%")
print(classification_report(y_syn, pred, target_names=["Normal", "Warning", "Critical"]))
print("Confusion matrix:")
print(confusion_matrix(y_syn, pred))

# ---------- save ----------
pd.DataFrame({"y_true": y_syn, "y_pred": pred}).to_csv(OUT_PATH, index=False)
print(f"\nSaved → {OUT_PATH}")
