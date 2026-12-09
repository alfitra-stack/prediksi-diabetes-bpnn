"""Prediksi Diabetes - BPNN (MLP + Adam) vs Logistic Regression vs Random Forest.
Jalankan:  python train_experiments.py
"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)
warnings.filterwarnings("ignore")

BASE = Path(__file__).parent
SEED = 42
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]

df = pd.read_csv(BASE / "data/diabetes.csv")
df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)   # nilai 0 mustahil -> missing
X, y = df[FEATURES], df["Outcome"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

def prep():  # imputer & scaler di-fit hanya pada data latih (tanpa data leakage)
    return [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]

def bpnn(hidden, lr, epoch, bs, seed=SEED):
    mlp = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                        learning_rate_init=lr, max_iter=epoch, batch_size=bs, alpha=1e-4,
                        n_iter_no_change=10_000, tol=0, random_state=seed)  # jalan penuh sejumlah epoch
    return Pipeline(prep() + [("clf", mlp)])

CONFIGS = {
    "BPNN-1": dict(hidden=(8,),        lr=0.01,  epoch=100, bs=16),
    "BPNN-2": dict(hidden=(16, 8),     lr=0.01,  epoch=100, bs=16),
    "BPNN-3": dict(hidden=(32, 16, 8), lr=0.001, epoch=200, bs=16),
    "BPNN-4": dict(hidden=(16, 8),     lr=0.001, epoch=200, bs=16),
    "BPNN-5": dict(hidden=(32, 16),    lr=0.001, epoch=300, bs=32),
}
def metrics(model, Xa, ya):
    p = model.predict_proba(Xa)[:, 1]; yh = (p >= 0.5).astype(int)
    return dict(Accuracy=accuracy_score(ya, yh), Precision=precision_score(ya, yh),
                Recall=recall_score(ya, yh), F1=f1_score(ya, yh), AUC=roc_auc_score(ya, p))

# ---------- 1) Eksperimen konfigurasi BPNN: pilih model terbaik via CV 5-fold pada DATA LATIH ----------
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows, fitted = [], {}
for name, c in CONFIGS.items():
    cv = cross_validate(bpnn(**c), X_tr, y_tr, cv=skf,
                        scoring=["accuracy", "f1", "roc_auc"], n_jobs=-1)
    m = bpnn(**c).fit(X_tr, y_tr); fitted[name] = m
    te = metrics(m, X_te, y_te)
    rows.append(dict(Model=name, HiddenLayer="-".join(map(str, c["hidden"])),
                     LearningRate=c["lr"], Epoch=c["epoch"], BatchSize=c["bs"],
                     CV_Accuracy=cv["test_accuracy"].mean(), CV_F1=cv["test_f1"].mean(),
                     CV_AUC=cv["test_roc_auc"].mean(), **{f"Test_{k}": v for k, v in te.items()}))
exp = pd.DataFrame(rows)
best_name = exp.sort_values(["CV_F1", "CV_AUC"], ascending=False).iloc[0]["Model"]
exp["Terbaik"] = exp["Model"].eq(best_name)
exp.round(4).to_csv(BASE / "results/eksperimen_bpnn.csv", index=False)
print(exp.round(4).to_string(index=False)); print("\nBPNN terbaik (CV F1):", best_name)

# ---------- 2) Perbandingan BPNN terbaik vs LogReg vs RF ----------
lr_m = Pipeline(prep() + [("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
rf_m = Pipeline([("imp", SimpleImputer(strategy="median")),
                 ("clf", RandomForestClassifier(n_estimators=300, random_state=SEED))])
final = {f"BPNN ({best_name})": fitted[best_name], "Logistic Regression": lr_m.fit(X_tr, y_tr),
         "Random Forest": rf_m.fit(X_tr, y_tr)}
cmp_rows, cms, rocs = [], {}, {}
for n, m in final.items():
    cmp_rows.append(dict(Model=n, **metrics(m, X_te, y_te)))
    cms[n] = confusion_matrix(y_te, m.predict(X_te))
    rocs[n] = roc_curve(y_te, m.predict_proba(X_te)[:, 1])
cmp = pd.DataFrame(cmp_rows); cmp.round(4).to_csv(BASE / "results/perbandingan_model.csv", index=False)
print("\n", cmp.round(4).to_string(index=False))
pd.DataFrame({n: c.ravel() for n, c in cms.items()}, index=["TN", "FP", "FN", "TP"]
             ).to_csv(BASE / "results/confusion_matrix.csv")

# ---------- 3) Uji kestabilan: 10 split acak berbeda (rata-rata ± SD) ----------
stab = {n: [] for n in final}
bc = CONFIGS[best_name]
for s in range(10):
    a, b, c_, d = train_test_split(X, y, test_size=0.2, stratify=y, random_state=100 + s)
    mk = {f"BPNN ({best_name})": bpnn(**bc, seed=s),
          "Logistic Regression": Pipeline(prep() + [("clf", LogisticRegression(max_iter=1000))]),
          "Random Forest": Pipeline([("imp", SimpleImputer(strategy="median")),
                                     ("clf", RandomForestClassifier(300, random_state=s))])}
    for n, m in mk.items(): stab[n].append(metrics(m.fit(a, c_), b, d))
srows = []
for n, L in stab.items():
    t = pd.DataFrame(L); srows.append(dict(Model=n, **{f"{k}_mean": t[k].mean() for k in t},
                                            **{f"{k}_std": t[k].std() for k in t}))
pd.DataFrame(srows).round(4).to_csv(BASE / "results/stabilitas_10_split.csv", index=False)
print("\n", pd.DataFrame(srows).round(4).to_string(index=False))

# ---------- 4) Gambar ----------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
for a, (n, c) in zip(ax, cms.items()):
    a.imshow(c, cmap="Blues")
    for i in range(2):
        for j in range(2): a.text(j, i, c[i, j], ha="center", va="center",
                                  color="white" if c[i, j] > c.max() / 2 else "black", fontsize=14)
    a.set_xticks([0, 1], ["Non-diabetes", "Diabetes"]); a.set_yticks([0, 1], ["Non-diabetes", "Diabetes"])
    a.set_xlabel("Prediksi"); a.set_ylabel("Aktual"); a.set_title(n, fontsize=10)
plt.tight_layout(); plt.savefig(BASE / "figures/confusion_matrix.png", dpi=200); plt.close()

plt.figure(figsize=(5, 4.2))
for n, (fp, tp, _) in rocs.items(): plt.plot(fp, tp, label=f"{n} (AUC={cmp.set_index('Model').loc[n,'AUC']:.3f})")
plt.plot([0, 1], [0, 1], "--", c="gray"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.legend(fontsize=8); plt.title("Kurva ROC"); plt.tight_layout(); plt.savefig(BASE / "figures/roc.png", dpi=200); plt.close()

plt.figure(figsize=(5.5, 3.8))
for n, m in fitted.items(): plt.plot(m.named_steps["clf"].loss_curve_, label=n)
plt.xlabel("Epoch"); plt.ylabel("Training loss"); plt.legend(fontsize=8); plt.title("Kurva loss BPNN")
plt.tight_layout(); plt.savefig(BASE / "figures/loss_curve.png", dpi=200); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
df.drop(columns="Outcome").isna().sum().plot.barh(ax=ax[0], color="#4C72B0"); ax[0].set_title("Missing value (nilai 0 -> NaN)")
y.value_counts().sort_index().rename({0: "Non-diabetes", 1: "Diabetes"}).plot.bar(ax=ax[1], color=["#4C72B0", "#DD8452"], rot=0)
ax[1].set_title("Distribusi kelas"); plt.tight_layout(); plt.savefig(BASE / "figures/eda.png", dpi=200); plt.close()

imp = pd.Series(final["Random Forest"].named_steps["clf"].feature_importances_, index=FEATURES).sort_values()
plt.figure(figsize=(5.5, 3.6)); imp.plot.barh(color="#4C72B0"); plt.title("Feature importance (Random Forest)")
plt.tight_layout(); plt.savefig(BASE / "figures/feature_importance.png", dpi=200); plt.close()

# ---------- 5) Simpan model untuk aplikasi ----------
joblib.dump(fitted[best_name], BASE / "models/bpnn_best.joblib")
medians = X_tr.median().round(3).to_dict()
json.dump(dict(best=best_name, config={**bc, "hidden": list(bc["hidden"])}, features=FEATURES,
               train_medians=medians, n_train=len(X_tr), n_test=len(X_te),
               test_metrics=metrics(fitted[best_name], X_te, y_te)),
          open(BASE / "models/meta.json", "w"), indent=2)
print("\nSelesai.")
