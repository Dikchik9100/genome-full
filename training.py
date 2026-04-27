"""
Genomic Disease Prediction — Training Script
Run this in Google Colab or locally ONCE.
Saves: rf_model.pkl, scaler.pkl, feature_names.pkl,
       label_encoder.pkl, validation_metrics.json
to ../backend/models/
"""
import numpy as np
import pandas as pd
import json, joblib, os
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve)
import warnings
warnings.filterwarnings("ignore")

OUT = Path(__file__).parent.parent / "backend" / "models"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("  GENOMIC DISEASE PREDICTION — TRAINING PIPELINE")
print("=" * 60)

# ── STEP 1: Load or generate dataset ─────────────────────────────────────────
DATA_PATH = Path(__file__).parent / "data" / "dataset.csv"

def generate_synthetic_gwas(n_samples=3000, n_snps=200, seed=42):
    """
    Synthetic GWAS dataset mimicking real T2D genomic structure.
    30 causal SNPs with realistic effect sizes; rest are noise.
    SNP values: 0 (AA), 1 (Aa), 2 (aa) — additive encoding.
    """
    rng = np.random.default_rng(seed)
    n_causal = 30
    
    # Generate SNP matrix
    mafs = rng.uniform(0.1, 0.5, n_snps)  # minor allele frequencies
    X = np.zeros((n_samples, n_snps), dtype=np.int8)
    for j in range(n_snps):
        p = mafs[j]
        X[:, j] = rng.choice([0, 1, 2], size=n_samples,
                               p=[(1-p)**2, 2*p*(1-p), p**2])
    
    # Causal SNP effect sizes
    betas = np.zeros(n_snps)
    causal_idx = rng.choice(n_snps, n_causal, replace=False)
    betas[causal_idx] = rng.normal(0, 0.3, n_causal)
    
    # Linear predictor + logistic link
    log_odds = X @ betas + rng.normal(0, 0.5, n_samples)
    prob = 1 / (1 + np.exp(-log_odds))
    y = (rng.uniform(size=n_samples) < prob).astype(int)
    
    # SNP column names (mix of known T2D rsIDs + synthetic)
    known = ["rs7903146","rs12255372","rs4506565","rs1801282","rs5219",
             "rs13266634","rs8050136","rs1111875","rs4402960","rs10811661"]
    cols = known[:min(10, n_snps)]
    cols += [f"rs{1000000 + i}" for i in range(n_snps - len(cols))]
    
    df = pd.DataFrame(X, columns=cols)
    df["label"] = y
    df.insert(0, "sample_id", [f"SAMPLE_{i:04d}" for i in range(n_samples)])
    return df

if DATA_PATH.exists():
    print(f"\n📂 Loading dataset from {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    label_col = next((c for c in df.columns if c.lower() in
                      ["label","disease","target","outcome","y"]), df.columns[-1])
else:
    print("\n⚙️  Generating synthetic GWAS dataset (3000 samples, 200 SNPs)...")
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_gwas()
    df.to_csv(DATA_PATH, index=False)
    label_col = "label"
    print(f"   Saved to {DATA_PATH}")

print(f"\n📊 Dataset shape: {df.shape}")
print(f"   Label column : '{label_col}'")
print(f"   Class balance: {df[label_col].value_counts().to_dict()}")

# ── STEP 2: Preprocess ────────────────────────────────────────────────────────
drop_cols = ["sample_id","id","patient_id", label_col]
X = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
y = df[label_col]

# Handle missing values
X = X.fillna(X.median(numeric_only=True))
X = X.select_dtypes(include=[np.number])
X = X.clip(0, 2)

feature_names = list(X.columns)
print(f"\n✅ Features after preprocessing: {len(feature_names)}")

le = LabelEncoder()
y_enc = le.fit_transform(y)

# ── STEP 3: Feature selection (RF importance) ─────────────────────────────────
print("\n🌲 Selecting top features via Random Forest importance...")
from sklearn.feature_selection import SelectFromModel
selector_rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
selector_rf.fit(X, y_enc)
importances = selector_rf.feature_importances_
top_idx = np.argsort(importances)[::-1][:50]
feature_names_selected = [feature_names[i] for i in top_idx]
X_sel = X[feature_names_selected].values
print(f"   Selected top {len(feature_names_selected)} features")

# ── STEP 4: Scale ─────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_sel)

# ── STEP 5: Train/test split ──────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.20, random_state=42, stratify=y_enc)
print(f"\n📦 Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ── STEP 6: Train all models ──────────────────────────────────────────────────
print("\n🏋️  Training models...")
models = {
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=12,
                               min_samples_leaf=2, random_state=42, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=150, learning_rate=0.05,
                               max_depth=4, random_state=42),
    "SVM (RBF)":           SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Naive Bayes":         GaussianNB(),
}

import time
results = {}
for name, clf in models.items():
    t0 = time.time()
    clf.fit(X_train, y_train)
    elapsed = round(time.time() - t0, 2)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]
    results[name] = {
        "model": clf,
        "accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "auc_roc":   round(roc_auc_score(y_test, y_prob), 4),
        "train_time_s": elapsed,
    }
    print(f"   {name:25s}  Acc={results[name]['accuracy']:.3f}  AUC={results[name]['auc_roc']:.3f}  ({elapsed}s)")

# ── STEP 7: 5-fold cross-validation on best model (RF) ───────────────────────
print("\n🔁 5-fold cross-validation on Random Forest...")
best_clf = models["Random Forest"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_res = cross_validate(best_clf, X_scaled, y_enc, cv=cv,
                         scoring=["accuracy","precision","recall","f1","roc_auc"],
                         return_train_score=False)
cv_folds = []
for i in range(5):
    cv_folds.append({
        "fold":      i + 1,
        "accuracy":  round(float(cv_res["test_accuracy"][i]),  4),
        "precision": round(float(cv_res["test_precision"][i]), 4),
        "recall":    round(float(cv_res["test_recall"][i]),    4),
        "f1":        round(float(cv_res["test_f1"][i]),        4),
        "auc":       round(float(cv_res["test_roc_auc"][i]),   4),
    })
    print(f"   Fold {i+1}: Acc={cv_folds[-1]['accuracy']:.3f}  AUC={cv_folds[-1]['auc']:.3f}")

# ── STEP 8: Confusion matrix ───────────────────────────────────────────────────
y_pred_best = best_clf.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
tn, fp, fn, tp = cm.ravel()

# ── STEP 9: ROC curves ────────────────────────────────────────────────────────
roc_data = {}
for name in ["Random Forest", "SVM (RBF)", "Logistic Regression"]:
    clf = models[name]
    y_prob = clf.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    # Downsample to 10 points for JSON
    idx = np.linspace(0, len(fpr)-1, 10, dtype=int)
    roc_data[name] = [[round(float(fpr[i]),3), round(float(tpr[i]),3)] for i in idx]

# ── STEP 10: Save artifacts ───────────────────────────────────────────────────
print("\n💾 Saving model artifacts...")
joblib.dump(best_clf,           OUT / "rf_model.pkl")
joblib.dump(scaler,             OUT / "scaler.pkl")
joblib.dump(feature_names_selected, OUT / "feature_names.pkl")
joblib.dump(le,                 OUT / "label_encoder.pkl")

rf_overall = {k:v for k,v in results["Random Forest"].items() if k != "model"}
metrics = {
    "overall": rf_overall,
    "confusion_matrix": {"tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)},
    "cross_validation": cv_folds,
    "model_comparison": [
        {"model": k, "accuracy": v["accuracy"], "auc": v["auc_roc"],
         "f1": v["f1"], "precision": v["precision"], "recall": v["recall"],
         "train_time_s": v["train_time_s"]}
        for k, v in results.items()
    ],
    "roc_curve": {
        "rf":  roc_data.get("Random Forest", []),
        "svm": roc_data.get("SVM (RBF)", []),
        "lr":  roc_data.get("Logistic Regression", []),
    },
    "n_train": int(X_train.shape[0]),
    "n_test":  int(X_test.shape[0]),
    "n_features": len(feature_names_selected),
}
# Remove non-serialisable model objects before saving
for v in metrics["model_comparison"]:
    v.pop("model", None)

with open(OUT / "validation_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\n✅ Artifacts saved to {OUT}/")
print(f"   rf_model.pkl             ({(OUT/'rf_model.pkl').stat().st_size//1024} KB)")
print(f"   scaler.pkl")
print(f"   feature_names.pkl")
print(f"   label_encoder.pkl")
print(f"   validation_metrics.json")
print("\n" + "=" * 60)
print("  TRAINING COMPLETE — Deploy backend now")
print("=" * 60)
print(f"\n  Best model accuracy : {results['Random Forest']['accuracy']:.3f}")
print(f"  Best model AUC-ROC  : {results['Random Forest']['auc_roc']:.3f}")
print(f"  Best model F1       : {results['Random Forest']['f1']:.3f}")
