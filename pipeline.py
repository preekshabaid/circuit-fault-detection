"""
pipeline.py
===========
End-to-end ML pipeline for circuit fault detection.

Stages
------
1. Load & validate data (missing values, dtypes, class balance).
2. EDA: correlation heatmap, class-balance plot, feature distributions.
3. Preprocessing: stratified 80/20 train-test split + StandardScaler.
4. Baseline model: Logistic Regression.
5. Advanced model: Random Forest (default hyperparameters).
6. Hyperparameter tuning: GridSearchCV over the Random Forest.
7. Final evaluation + visualizations:
      - confusion_matrix.png
      - roc_curve.png
      - feature_importance.png
8. Prints a full metrics summary (accuracy, precision, recall, F1, ROC-AUC)
   for Logistic Regression, default Random Forest, and tuned Random Forest,
   and writes it to results_summary.json / results_summary.md.

Run:
    python pipeline.py
"""

import json
import warnings

import matplotlib
matplotlib.use("Agg")  # headless / no display backend needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")

RANDOM_STATE = 42
DATA_PATH = "circuit_data.csv"

FEATURE_COLUMNS = [
    "resonant_frequency_hz",
    "peak_current_a",
    "impedance_at_resonance_ohm",
    "phase_at_resonance_deg",
    "voltage_r_at_resonance_v",
    "voltage_l_at_resonance_v",
    "voltage_c_at_resonance_v",
    "bandwidth_hz",
    "quality_factor",
    "damping_ratio",
    "gain_at_1khz",
    "gain_at_10khz",
    "phase_at_1khz_deg",
    "phase_at_10khz_deg",
    "current_at_1khz_a",
]
TARGET_COLUMN = "target"


# --------------------------------------------------------------------------
# 1. Load & validate
# --------------------------------------------------------------------------
def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    print("=" * 70)
    print("STEP 1: LOAD & VALIDATE DATA")
    print("=" * 70)
    print(f"Shape: {df.shape}")

    missing = df.isnull().sum().sum()
    print(f"Missing values total: {missing}")
    if missing > 0:
        print("Dropping rows with missing values...")
        df = df.dropna().reset_index(drop=True)

    print(f"Class balance:\n{df[TARGET_COLUMN].value_counts()}")
    print(f"Class balance (%):\n{df[TARGET_COLUMN].value_counts(normalize=True) * 100}")
    return df


# --------------------------------------------------------------------------
# 2. EDA
# --------------------------------------------------------------------------
def run_eda(df):
    print("\n" + "=" * 70)
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print("=" * 70)
    print(df[FEATURE_COLUMNS].describe().T)

    # Class balance plot
    plt.figure(figsize=(5, 4))
    ax = sns.countplot(data=df, x=TARGET_COLUMN, hue=TARGET_COLUMN,
                        palette=["#2ecc71", "#e74c3c"], legend=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Normal (0)", "Faulty (1)"])
    ax.set_title("Class Balance: Normal vs Faulty")
    ax.set_xlabel("")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig("class_balance.png", dpi=150)
    plt.close()
    print("Saved class_balance.png")

    # Correlation heatmap
    plt.figure(figsize=(11, 9))
    corr = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                square=True, cbar_kws={"shrink": 0.8}, annot_kws={"size": 7})
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig("correlation_matrix.png", dpi=150)
    plt.close()
    print("Saved correlation_matrix.png")

    # Key feature distributions split by class
    key_feats = ["resonant_frequency_hz", "quality_factor",
                 "gain_at_1khz", "phase_at_resonance_deg"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, feat in zip(axes.ravel(), key_feats):
        sns.kdeplot(data=df, x=feat, hue=TARGET_COLUMN, fill=True,
                    common_norm=False, alpha=0.4, ax=ax,
                    palette=["#2ecc71", "#e74c3c"])
        ax.set_title(feat)
    plt.suptitle("Key Feature Distributions: Normal vs Faulty", y=1.02)
    plt.tight_layout()
    plt.savefig("feature_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved feature_distributions.png")


# --------------------------------------------------------------------------
# 3. Preprocessing
# --------------------------------------------------------------------------
def preprocess(df):
    print("\n" + "=" * 70)
    print("STEP 3: PREPROCESSING (STRATIFIED SPLIT + SCALING)")
    print("=" * 70)

    X = df[FEATURE_COLUMNS].values
    y = df[TARGET_COLUMN].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    print(f"Train class balance: {np.bincount(y_train)}")
    print(f"Test class balance:  {np.bincount(y_test)}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# --------------------------------------------------------------------------
# Metric helper
# --------------------------------------------------------------------------
def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") \
        else model.decision_function(X_test)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    print(f"\n--- {name} ---")
    for k, v in metrics.items():
        if k != "model":
            print(f"{k:>12}: {v:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Faulty"]))

    return metrics, y_pred, y_proba


# --------------------------------------------------------------------------
# 4. Baseline: Logistic Regression
# --------------------------------------------------------------------------
def train_baseline(X_train, y_train):
    print("\n" + "=" * 70)
    print("STEP 4: BASELINE MODEL - LOGISTIC REGRESSION")
    print("=" * 70)
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


# --------------------------------------------------------------------------
# 5. Advanced: Random Forest (default)
# --------------------------------------------------------------------------
def train_random_forest(X_train, y_train):
    print("\n" + "=" * 70)
    print("STEP 5: ADVANCED MODEL - RANDOM FOREST (DEFAULT PARAMS)")
    print("=" * 70)
    model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


# --------------------------------------------------------------------------
# 5b. Advanced: SVM
# --------------------------------------------------------------------------
def train_svm(X_train, y_train):
    print("\n" + "=" * 70)
    print("STEP 5b: ADVANCED MODEL - SVM (RBF KERNEL)")
    print("=" * 70)
    model = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


# --------------------------------------------------------------------------
# 6. Hyperparameter tuning: GridSearchCV on Random Forest
# --------------------------------------------------------------------------
def tune_random_forest(X_train, y_train):
    print("\n" + "=" * 70)
    print("STEP 6: HYPERPARAMETER TUNING - GRIDSEARCHCV ON RANDOM FOREST")
    print("=" * 70)

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 8, 15],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid_search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE),
        param_grid=param_grid,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)

    print(f"\nBest params: {grid_search.best_params_}")
    print(f"Best CV F1 score: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_


# --------------------------------------------------------------------------
# 7. Visualizations
# --------------------------------------------------------------------------
def plot_confusion_matrix(y_test, y_pred, model_name="Tuned Random Forest"):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5.5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                   display_labels=["Normal", "Faulty"])
    disp.plot(cmap="Blues", values_format="d", colorbar=True)
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved confusion_matrix.png")


def plot_roc_curve(results, y_test):
    """results: dict of model_name -> y_proba"""
    plt.figure(figsize=(6.5, 5.5))
    for name, y_proba in results.items():
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc_val = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc_val:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1, label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Model Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=150)
    plt.close()
    print("Saved roc_curve.png")


def plot_feature_importance(model, feature_names, model_name="Tuned Random Forest"):
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1]

    plt.figure(figsize=(9, 6))
    sns.barplot(x=importances[idx], y=np.array(feature_names)[idx],
                hue=np.array(feature_names)[idx], palette="viridis", legend=False)
    plt.title(f"Feature Importance - {model_name}")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()
    print("Saved feature_importance.png")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    df = load_data()
    run_eda(df)
    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    all_metrics = []

    # Baseline
    log_reg = train_baseline(X_train, y_train)
    lr_metrics, lr_pred, lr_proba = evaluate_model(
        "Logistic Regression (Baseline)", log_reg, X_test, y_test)
    all_metrics.append(lr_metrics)

    # Random Forest (default)
    rf_default = train_random_forest(X_train, y_train)
    rf_metrics, rf_pred, rf_proba = evaluate_model(
        "Random Forest (Default)", rf_default, X_test, y_test)
    all_metrics.append(rf_metrics)

    # SVM
    svm_model = train_svm(X_train, y_train)
    svm_metrics, svm_pred, svm_proba = evaluate_model(
        "SVM (RBF Kernel)", svm_model, X_test, y_test)
    all_metrics.append(svm_metrics)

    # Hyperparameter tuning
    rf_tuned, best_params, best_cv_f1 = tune_random_forest(X_train, y_train)
    tuned_metrics, tuned_pred, tuned_proba = evaluate_model(
        "Random Forest (Tuned - GridSearchCV)", rf_tuned, X_test, y_test)
    tuned_metrics["best_params"] = best_params
    tuned_metrics["best_cv_f1"] = best_cv_f1
    all_metrics.append(tuned_metrics)

    # --- Visualizations (final/best model = tuned Random Forest) ---
    print("\n" + "=" * 70)
    print("STEP 7: VISUALIZATION")
    print("=" * 70)
    plot_confusion_matrix(y_test, tuned_pred, model_name="Tuned Random Forest")
    plot_roc_curve(
        {
            "Logistic Regression": lr_proba,
            "Random Forest (Default)": rf_proba,
            "SVM (RBF)": svm_proba,
            "Random Forest (Tuned)": tuned_proba,
        },
        y_test,
    )
    plot_feature_importance(rf_tuned, FEATURE_COLUMNS, model_name="Tuned Random Forest")

    # --- Save results summary ---
    print("\n" + "=" * 70)
    print("FINAL RESULTS SUMMARY")
    print("=" * 70)
    summary_df = pd.DataFrame(all_metrics)[
        ["model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]
    ]
    print(summary_df.to_string(index=False))

    summary_df.to_csv("results_summary.csv", index=False)
    with open("results_summary.json", "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)

    print("\nSaved results_summary.csv and results_summary.json")
    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
