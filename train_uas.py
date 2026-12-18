"""
UAS Pembelajaran Mesin - Klasifikasi Risiko Stroke (Decision Tree)
Melanjutkan proyek UTS: masalah, dataset, target, dan algoritma yang sama.

Pipeline: pembersihan -> split (seed sama dengan UTS) -> preprocessing (fit hanya
pada train) -> tuning dengan validasi silang pada train -> evaluasi pada test ->
tiga contoh prediksi -> simpan model + preprocessing.

Jalankan:  python train_uas.py --data healthcare-dataset-stroke-data.csv
"""
import argparse
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

# ---------------- Konfigurasi (sama dengan UTS) ----------------
SEED = 42
TEST_SIZE = 0.2
TARGET = "stroke"
NUM_COLS = ["age", "avg_glucose_level", "bmi"]
BIN_COLS = ["hypertension", "heart_disease"]
CAT_COLS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def make_preprocessor(scale):
    """Imputasi median + (opsional) scaling untuk numerik, one-hot untuk kategorikal.
    Semuanya di-fit hanya pada data train saat pipeline.fit() dipanggil."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_COLS),
        ("bin", "passthrough", BIN_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])


def load_and_clean(path):
    df = pd.read_csv(path)
    n0 = len(df)
    df = df.drop(columns="id").drop_duplicates()
    df = df[df["gender"] != "Other"]
    print(f"Data awal {n0} baris -> setelah pembersihan {len(df)} baris")
    return df


def metrics_row(name, model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
        "PR-AUC": average_precision_score(y_test, proba),
    }


def pick_examples(model, X_test, y_test):
    """Ambil 3 contoh: TP (stroke terdeteksi), FN (stroke terlewat), FP (alarm palsu).
    Jika salah satu tidak ada, diganti TN."""
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    y = y_test.to_numpy()
    groups = {
        "Benar: stroke terdeteksi (TP)": np.where((y == 1) & (pred == 1))[0],
        "Salah: stroke terlewat (FN)": np.where((y == 1) & (pred == 0))[0],
        "Salah: alarm palsu (FP)": np.where((y == 0) & (pred == 1))[0],
    }
    tn = np.where((y == 0) & (pred == 0))[0]
    rows = []
    for label, idx in groups.items():
        if len(idx) == 0:
            if len(tn) == 0:
                continue
            label, idx = "Benar: tidak stroke (TN)", tn
        i = idx[0]
        r = X_test.iloc[[i]].copy()
        r.insert(0, "Kategori", label)
        r["Aktual"] = int(y[i])
        r["Prediksi"] = int(pred[i])
        r["P(stroke)"] = round(float(proba[i]), 3)
        rows.append(r)
    return pd.concat(rows)


def main(args):
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # 1. Data + split (parameter sama dengan UTS -> pembagian identik)
    df = load_and_clean(args.data)
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    print(f"Train {X_train.shape}, stroke={y_train.mean():.4f} | "
          f"Test {X_test.shape}, stroke={y_test.mean():.4f}")

    # 2. Baseline (selalu menebak 'tidak stroke')
    dummy = Pipeline([("prep", make_preprocessor(False)),
                      ("clf", DummyClassifier(strategy="most_frequent"))]).fit(X_train, y_train)

    # 3. Decision Tree + tuning (validasi silang HANYA pada train)
    dt_pipe = Pipeline([("prep", make_preprocessor(False)),
                        ("clf", DecisionTreeClassifier(random_state=SEED))])
    dt_grid = {
        "clf__criterion": ["gini", "entropy"],
        "clf__max_depth": [3, 4, 5, 6, 8, None],
        "clf__min_samples_leaf": [1, 5, 10, 20],
        "clf__class_weight": [None, "balanced"],
    }
    dt_search = GridSearchCV(dt_pipe, dt_grid, scoring="f1", cv=CV, n_jobs=-1)
    dt_search.fit(X_train, y_train)
    dt_model = dt_search.best_estimator_
    print("\nParameter terbaik Decision Tree:", dt_search.best_params_)
    print(f"F1 validasi silang (train): {dt_search.best_score_:.4f}")

    # 4. Pembanding: Logistic Regression (perlu scaling)
    lr_pipe = Pipeline([("prep", make_preprocessor(True)),
                        ("clf", LogisticRegression(max_iter=2000, random_state=SEED))])
    lr_grid = {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]}
    lr_search = GridSearchCV(lr_pipe, lr_grid, scoring="f1", cv=CV, n_jobs=-1)
    lr_search.fit(X_train, y_train)
    lr_model = lr_search.best_estimator_
    print("Parameter terbaik Logistic Regression:", lr_search.best_params_)
    print(f"F1 validasi silang (train): {lr_search.best_score_:.4f}")

    # 5. Evaluasi pada data test (dipakai sekali)
    table = pd.DataFrame([
        metrics_row("Baseline (selalu tidak stroke)", dummy, X_test, y_test),
        metrics_row("Logistic Regression", lr_model, X_test, y_test),
        metrics_row("Decision Tree (utama)", dt_model, X_test, y_test),
    ]).round(4)
    print("\n=== HASIL EVALUASI PADA DATA TEST ===")
    print(table.to_string(index=False))
    table.to_csv("outputs/perbandingan_model.csv", index=False)

    pred = dt_model.predict(X_test)
    print("\n=== Classification report (Decision Tree) ===")
    print(classification_report(y_test, pred, target_names=["tidak stroke", "stroke"], zero_division=0))
    cm = confusion_matrix(y_test, pred)
    print("Confusion matrix [[TN FP] [FN TP]]:\n", cm)

    # 6. Grafik
    ConfusionMatrixDisplay(cm, display_labels=["tidak stroke", "stroke"]).plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix - Decision Tree (data test)")
    plt.savefig("outputs/confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    names = dt_model.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    imp = pd.Series(dt_model.named_steps["clf"].feature_importances_, index=names)
    imp = imp.sort_values(ascending=False).head(10)[::-1]
    imp.plot(kind="barh", color="#4472C4")
    plt.title("10 fitur terpenting - Decision Tree")
    plt.xlabel("Importance")
    plt.savefig("outputs/feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nFitur terpenting:\n", imp[::-1].round(4).to_string())

    plt.figure(figsize=(16, 8))
    plot_tree(dt_model.named_steps["clf"], feature_names=names, class_names=["tidak", "stroke"],
              max_depth=3, filled=True, fontsize=8)
    plt.title("Decision Tree (ditampilkan sampai kedalaman 3)")
    plt.savefig("outputs/decision_tree.png", dpi=150, bbox_inches="tight")
    plt.close()

    table.set_index("Model")[["Precision", "Recall", "F1"]].plot(kind="bar", rot=15, figsize=(8, 4))
    plt.title("Perbandingan model pada data test")
    plt.ylim(0, 1)
    plt.savefig("outputs/perbandingan_model.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 7. Tiga contoh prediksi
    contoh = pick_examples(dt_model, X_test, y_test)
    contoh.to_csv("outputs/contoh_prediksi.csv", index=False)
    print("\n=== TIGA CONTOH PREDIKSI ===")
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(contoh.to_string(index=False))

    # 8. Simpan model + preprocessing (satu pipeline) dan konfigurasi
    joblib.dump(dt_model, "models/stroke_dt_pipeline.joblib")
    joblib.dump(lr_model, "models/stroke_lr_pipeline.joblib")
    config = {
        "seed": SEED, "test_size": TEST_SIZE, "target": TARGET,
        "dt_best_params": {k: (None if v is None else v) for k, v in dt_search.best_params_.items()},
        "lr_best_params": lr_search.best_params_,
        "dt_cv_f1_train": round(float(dt_search.best_score_), 4),
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "metrics_test": table.to_dict(orient="records"),
    }
    with open("outputs/konfigurasi_dan_hasil.json", "w") as f:
        json.dump(config, f, indent=2, default=str)
    print("\nTersimpan: models/*.joblib, outputs/*.png, outputs/*.csv, outputs/konfigurasi_dan_hasil.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="healthcare-dataset-stroke-data.csv")
    main(p.parse_args())
