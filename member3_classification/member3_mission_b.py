"""
Member 3 — Mission B (Classification) & Error Analysis
Project 13: UCI Combined Cycle Power Plant (CCPP)

Deliverables:
1. Train-only low-power threshold (computed strictly on train.csv).
2. Majority baseline + >= 3 classifiers (Logistic Regression, Random Forest, KNN, Decision Tree).
3. Hyperparameter tuning on validation set (val.csv) only.
4. Confusion matrices & Precision / Recall / F1 / Accuracy.
5. Comparison against "Member 2's regressor then threshold" (reg_pipeline.joblib).
6. Error analysis on >= 2 hard subgroups + FP vs. FN cost evaluation.
7. Export best classifier pipeline as clf_pipeline.joblib.

Command-line version of member3_mission_b.ipynb; both write the same output files.
Run notebooks/02_regression.ipynb first: this script loads models/reg_pipeline.joblib.
"""

from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = Path(__file__).resolve().parent
PLOTS_DIR = OUT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
RANDOM_STATE = 42


def load_splits():
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    return train_df, val_df, test_df


def evaluate_binary(y_true, y_pred, name):
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def plot_confusion_matrix(y_true, y_pred, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    labels = ["Normal (0)", "Low Power (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="Actual",
        title=title,
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def main():
    # 1. Load frozen splits
    train_df, val_df, test_df = load_splits()

    # Guardrail: Never use PE as an input feature
    X_train, y_train_pe = train_df[FEATURES], train_df[TARGET]
    X_val, y_val_pe = val_df[FEATURES], val_df[TARGET]
    X_test, y_test_pe = test_df[FEATURES], test_df[TARGET]

    # 2. Compute train-only low-power threshold (25th percentile of PE on train)
    threshold = float(np.percentile(y_train_pe, 25))
    y_train = (y_train_pe < threshold).astype(int)
    y_val = (y_val_pe < threshold).astype(int)
    y_test = (y_test_pe < threshold).astype(int)

    print(f"Train-only low-power threshold (25th percentile of PE): {threshold:.2f} MW")
    print(f"Class balance (Low Power = 1): train={y_train.mean():.3f}, val={y_val.mean():.3f}, test={y_test.mean():.3f}")

    # 3. Majority baseline
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    val_results = [evaluate_binary(y_val, baseline.predict(X_val), "Majority Baseline")]

    # 4. Tune >= 3 classifiers on validation set
    candidates = {
        "LogisticRegression": [
            ("C=0.1", Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.1, random_state=RANDOM_STATE))])),
            ("C=1.0", Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=1.0, random_state=RANDOM_STATE))])),
            ("C=10.0", Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=10.0, random_state=RANDOM_STATE))])),
        ],
        "RandomForest": [
            ("n=100,d=5", Pipeline([("clf", RandomForestClassifier(n_estimators=100, max_depth=5, random_state=RANDOM_STATE))])),
            ("n=100,d=10", Pipeline([("clf", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=RANDOM_STATE))])),
            ("n=200,d=None", Pipeline([("clf", RandomForestClassifier(n_estimators=200, max_depth=None, random_state=RANDOM_STATE))])),
        ],
        "KNN": [
            ("k=5", Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=5))])),
            ("k=11", Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=11))])),
            ("k=21", Pipeline([("scaler", StandardScaler()), ("clf", KNeighborsClassifier(n_neighbors=21))])),
        ],
        "DecisionTree": [
            ("d=4", Pipeline([("clf", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE))])),
            ("d=8", Pipeline([("clf", DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE))])),
            ("d=12", Pipeline([("clf", DecisionTreeClassifier(max_depth=12, random_state=RANDOM_STATE))])),
        ],
    }

    best_per_family = {}
    overall_best_name = None
    overall_best_f1 = -1.0
    overall_best_pipe = None

    for family, configs in candidates.items():
        best_f1 = -1.0
        best_cfg = None
        best_pipe = None
        for cfg_name, pipe in configs:
            pipe.fit(X_train, y_train)
            preds = pipe.predict(X_val)
            metrics = evaluate_binary(y_val, preds, f"{family} ({cfg_name})")
            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_cfg = metrics
                best_pipe = pipe
        best_per_family[family] = (best_cfg, best_pipe)
        val_results.append(best_cfg)
        if best_f1 > overall_best_f1:
            overall_best_f1 = best_f1
            overall_best_name = best_cfg["model"]
            overall_best_pipe = best_pipe

    # 5. Compare against Member 2's regressor then threshold
    reg_path = BASE_DIR / "models" / "reg_pipeline.joblib"
    reg_pipe = joblib.load(reg_path)
    reg_val_preds = (reg_pipe.predict(X_val) < threshold).astype(int)
    val_results.append(evaluate_binary(y_val, reg_val_preds, "Member 2 Regressor -> Threshold"))

    val_df_res = pd.DataFrame(val_results)
    print("\n--- Validation Results ---")
    print(val_df_res.to_string(index=False))

    # 6. Final Test Evaluation (touch test.csv once at the end)
    test_preds = overall_best_pipe.predict(X_test)
    reg_test_preds = (reg_pipe.predict(X_test) < threshold).astype(int)

    test_results = [
        evaluate_binary(y_test, baseline.predict(X_test), "Majority Baseline"),
        evaluate_binary(y_test, test_preds, f"Best Classifier: {overall_best_name}"),
        evaluate_binary(y_test, reg_test_preds, "Member 2 Regressor -> Threshold"),
    ]
    test_df_res = pd.DataFrame(test_results)
    print("\n--- Final Test Results ---")
    print(test_df_res.to_string(index=False))

    # Confusion matrices on test set
    plot_confusion_matrix(
        y_test,
        test_preds,
        f"Test Confusion Matrix: {overall_best_name}",
        PLOTS_DIR / "cm_best_classifier_test.png",
    )
    plot_confusion_matrix(
        y_test,
        reg_test_preds,
        "Test Confusion Matrix: Regressor -> Threshold",
        PLOTS_DIR / "cm_regressor_threshold_test.png",
    )

    # 7. Error Analysis on >= 2 Hard Subgroups (Test Set)
    # Compare subgroups on accuracy, not F1 alone: hot / high-vacuum rows are ~80% low-power
    # (vs. 26% overall), which raises F1 even though accuracy is lower.
    # Subgroup 1: Near-threshold boundary cases (|PE - threshold| <= 5 MW)
    # Subgroup 2: High-temperature regime (AT >= 75th percentile of train AT)
    # Subgroup 3: High-vacuum regime (V >= 75th percentile of train V)
    at_q75 = float(np.percentile(X_train["AT"], 75))
    v_q75 = float(np.percentile(X_train["V"], 75))

    subgroups = {
        "All Test": np.ones(len(test_df), dtype=bool),
        "Boundary (|PE - thresh| <= 5 MW)": (np.abs(y_test_pe - threshold) <= 5.0).values,
        f"High Temp (AT >= {at_q75:.1f} C)": (X_test["AT"] >= at_q75).values,
        f"High Vacuum (V >= {v_q75:.1f} cmHg)": (X_test["V"] >= v_q75).values,
    }

    subgroup_rows = []
    for sg_name, mask in subgroups.items():
        if mask.sum() == 0:
            continue
        m = evaluate_binary(y_test[mask], test_preds[mask], sg_name)
        m["n_samples"] = int(mask.sum())
        cm = confusion_matrix(y_test[mask], test_preds[mask], labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        m["FP"] = int(fp)
        m["FN"] = int(fn)
        subgroup_rows.append(m)

    sg_df = pd.DataFrame(subgroup_rows)
    print("\n--- Subgroup Error Analysis (Test Set) ---")
    print(sg_df.to_string(index=False))

    # 8. Save outputs
    joblib.dump(overall_best_pipe, OUT_DIR / "clf_pipeline.joblib")
    models_dir = BASE_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(overall_best_pipe, models_dir / "clf_pipeline.joblib")
    val_df_res.to_csv(OUT_DIR / "validation_metrics.csv", index=False)
    test_df_res.to_csv(OUT_DIR / "test_metrics.csv", index=False)
    sg_df.to_csv(OUT_DIR / "subgroup_analysis.csv", index=False)

    summary = {
        "threshold_mw": threshold,
        "best_classifier": overall_best_name,
        "at_q75": at_q75,
        "v_q75": v_q75,
        "fp_vs_fn_note": (
            "False Negatives (missing a low-power event) risk grid under-supply "
            "and reserve shortfalls, whereas False Positives (false low-power alarm) "
            "trigger unnecessary backup generation dispatch."
        ),
    }
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved clf_pipeline.joblib and artifacts to {OUT_DIR}")


if __name__ == "__main__":
    main()
