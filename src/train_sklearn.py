# ============================================================
# FILE: src/train_sklearn.py
# PURPOSE: Train & evaluate classical ML models
# PHASE: 3 - Classical Machine Learning
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow
import mlflow.sklearn
import joblib
import os

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE

from data_processing import run_full_pipeline

# -------------------------------------------------------
# WHAT: MLflow tracks every experiment automatically
# WHY:  In real ML projects you run 100s of experiments.
#       MLflow logs params, metrics, and models so you
#       can compare runs and reproduce the best one.
# INTERVIEW: 'I used MLflow for experiment tracking —
#             logging hyperparameters, metrics like AUC-ROC,
#             and the trained model artifact for each run.'
# -------------------------------------------------------
mlflow.set_experiment("customer-churn-classical-ml")


def handle_imbalance(X_train, y_train):
    """
    WHAT: SMOTE = Synthetic Minority Oversampling Technique
    WHY:  Our dataset has ~26% churn vs 74% non-churn.
          Models trained on imbalanced data are biased toward
          the majority class. SMOTE creates synthetic samples
          of the minority class (churners) to balance it.
    HOW:  SMOTE finds k-nearest neighbors for each minority
          sample and creates new synthetic points between them.
    INTERVIEW: 'I identified class imbalance (26% churn) and
                applied SMOTE on the TRAINING set only. Never
                apply SMOTE to test data — that would be data
                leakage and give inflated results.'
    """
    print("\n[SMOTE] Handling class imbalance...")
    print(f"  Before: {pd.Series(y_train).value_counts().to_dict()}")
    
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    
    print(f"  After : {pd.Series(y_resampled).value_counts().to_dict()}")
    print("✅ SMOTE applied on training data only")
    return X_resampled, y_resampled


def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate model and return metrics"""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc_roc  = roc_auc_score(y_test, y_prob)

    print(f"\n{'='*50}")
    print(f"  MODEL: {model_name}")
    print(f"{'='*50}")
    print(f"  Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  AUC-ROC  : {auc_roc:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    return {"accuracy": accuracy, "auc_roc": auc_roc, "y_pred": y_pred, "y_prob": y_prob}


def plot_confusion_matrix(y_test, y_pred, model_name):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13)
    plt.tight_layout()
    os.makedirs("outputs/plots", exist_ok=True)
    plt.savefig(f"outputs/plots/cm_{model_name.replace(' ', '_')}.png", dpi=150)
    plt.close()


def train_all_models(X_train, X_test, y_train, y_test):
    """Train, evaluate, and log all classical ML models"""

    # Handle imbalance using SMOTE (on train only!)
    X_train_bal, y_train_bal = handle_imbalance(X_train, y_train)

    # --------------------------------------------------------
    # Define all models to compare
    # WHY compare multiple: Different algorithms have different
    # strengths. We let data decide the best one.
    # --------------------------------------------------------
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight="balanced"    # alternative to SMOTE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,          # 100 decision trees
            max_depth=10,
            random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=42,
            verbose=-1
        ),
    }

    results = {}

    for model_name, model in models.items():
        with mlflow.start_run(run_name=model_name):

            # Train
            print(f"\n🔄 Training: {model_name}...")
            model.fit(X_train_bal, y_train_bal)

            # Evaluate
            metrics = evaluate_model(model, X_test, y_test, model_name)
            results[model_name] = metrics

            # Log to MLflow
            mlflow.log_param("model_type", model_name)
            mlflow.log_metric("accuracy", metrics["accuracy"])
            mlflow.log_metric("auc_roc", metrics["auc_roc"])
            mlflow.sklearn.log_model(model, "model")

            # Plot confusion matrix
            plot_confusion_matrix(y_test, metrics["y_pred"], model_name)

            # Save model
            os.makedirs("models", exist_ok=True)
            joblib.dump(model, f"models/{model_name.replace(' ', '_')}.pkl")
            print(f"  💾 Model saved → models/{model_name.replace(' ', '_')}.pkl")

    return results


def print_summary(results):
    """Print final comparison table"""
    print("\n" + "=" * 55)
    print("  FINAL MODEL COMPARISON")
    print("=" * 55)
    print(f"{'Model':<25} {'Accuracy':>10} {'AUC-ROC':>10}")
    print("-" * 45)
    for model_name, metrics in sorted(results.items(), key=lambda x: x[1]["auc_roc"], reverse=True):
        print(f"{model_name:<25} {metrics['accuracy']*100:>9.2f}% {metrics['auc_roc']:>10.4f}")


if __name__ == "__main__":
    print("\n🚀 Starting Classical ML Training Pipeline...")
    X_train, X_test, y_train, y_test, scaler = run_full_pipeline()
    results = train_all_models(X_train, X_test, y_train, y_test)
    print_summary(results)
    print("\n✅ All models trained! Check MLflow UI: mlflow ui")
