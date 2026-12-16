"""
=============================================================
  src/evaluator.py  –  Model Evaluation & Metrics
=============================================================
Computes all relevant classification metrics and explains them.

METRIC GUIDE
------------
Accuracy   : (TP+TN) / Total – overall correctness.
             MISLEADING when classes are imbalanced (99 % benign traffic
             → a model predicting "always benign" has 99 % accuracy but
             detects ZERO attacks).

Precision  : TP / (TP + FP) – of all flagged alerts, how many are real?
             Low precision → many false alarms (alert fatigue).

Recall     : TP / (TP + FN) – of all real attacks, how many did we catch?
             Low recall → missed attacks (dangerous!).

F1-score   : Harmonic mean of Precision & Recall.
             Best single metric for imbalanced security datasets.

Confusion Matrix:  Shows TP, TN, FP, FN per class visually.
"""

import logging
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)
from sklearn.preprocessing import label_binarize

log = logging.getLogger(__name__)
OUTPUTS_DIR = "outputs/"


# ──────────────────────────────────────────────────────────────────────────────
#  EVALUATION
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_model(name: str,
                   model,
                   X_test: np.ndarray,
                   y_test: np.ndarray,
                   label_names: list[str]) -> dict:
    """
    Compute and print all metrics for one model.

    Returns a dict suitable for comparison across models.
    """
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    log.info("\n" + "=" * 55)
    log.info("MODEL: %s", name)
    log.info("=" * 55)
    log.info("Accuracy  : %.4f", acc)
    log.info("Precision : %.4f", prec)
    log.info("Recall    : %.4f", rec)
    log.info("F1-Score  : %.4f", f1)
    log.info("\nClassification Report:\n%s",
             classification_report(y_test, y_pred,
                                   target_names=label_names,
                                   zero_division=0))

    return {
        "Model":     name,
        "Accuracy":  acc,
        "Precision": prec,
        "Recall":    rec,
        "F1-Score":  f1,
    }


def evaluate_all(trained_models: dict,
                 X_test: np.ndarray,
                 y_test: np.ndarray,
                 label_names: list[str]) -> pd.DataFrame:
    """Evaluate every model and return a comparison DataFrame."""
    results = []
    for name, model in trained_models.items():
        row = evaluate_model(name, model, X_test, y_test, label_names)
        results.append(row)

    df = pd.DataFrame(results).set_index("Model")
    df = df.sort_values("F1-Score", ascending=False)

    log.info("\n%s\nFINAL COMPARISON TABLE\n%s\n%s",
             "=" * 55, "=" * 55, df.to_string())
    return df


# ──────────────────────────────────────────────────────────────────────────────
#  VISUALISATION
# ──────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(model,
                          X_test: np.ndarray,
                          y_test: np.ndarray,
                          label_names: list[str],
                          model_name: str,
                          save: bool = True) -> None:
    """Normalised heat-map confusion matrix."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, normalize="true")

    # Trim label names to fit the plot
    short_labels = [l[:15] for l in label_names]

    fig, ax = plt.subplots(figsize=(max(8, len(label_names)),
                                   max(6, len(label_names))))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=short_labels, yticklabels=short_labels, ax=ax)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Confusion Matrix – {model_name}", fontsize=14)
    plt.tight_layout()

    if save:
        path = os.path.join(OUTPUTS_DIR,
                            f"cm_{model_name.replace(' ', '_').lower()}.png")
        plt.savefig(path, dpi=150)
        log.info("Saved confusion matrix → %s", path)
    plt.show()
    plt.close()


def plot_model_comparison(results_df: pd.DataFrame,
                          save: bool = True) -> None:
    """Grouped bar chart comparing models on all four metrics."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(results_df))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]

    for i, (metric, color) in enumerate(zip(metrics, colors)):
        bars = ax.bar(x + i * width, results_df[metric],
                      width, label=metric, color=color, alpha=0.85)
        # Add value labels on bars
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(results_df.index, rotation=15, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison", fontsize=14)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(OUTPUTS_DIR, "model_comparison.png")
        plt.savefig(path, dpi=150)
        log.info("Saved comparison chart → %s", path)
    plt.show()
    plt.close()


def plot_class_distribution(y_raw: pd.Series,
                             save: bool = True) -> None:
    """Horizontal bar chart of class frequencies."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    counts = y_raw.value_counts().sort_values()

    fig, ax = plt.subplots(figsize=(10, max(4, len(counts) * 0.5)))
    colors = sns.color_palette("husl", len(counts))
    bars = ax.barh(counts.index, counts.values, color=colors)

    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_width() + counts.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:,}", va="center", fontsize=9)

    ax.set_xlabel("Number of Samples")
    ax.set_title("Class Distribution in Dataset", fontsize=14)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(OUTPUTS_DIR, "class_distribution.png")
        plt.savefig(path, dpi=150)
        log.info("Saved class distribution → %s", path)
    plt.show()
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame,
                              top_n: int = 20,
                              save: bool = True) -> None:
    """
    Pearson correlation heatmap for the top-N most variable features.
    WHY: Highly correlated features are redundant – this informs feature
    selection and explains model behaviour.
    """
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    numeric = df.select_dtypes(include=[np.number])

    # Select top-N most-variant columns for readability
    top_cols = numeric.var().nlargest(top_n).index.tolist()
    corr = numeric[top_cols].corr()

    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool))  # hide upper triangle
    sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0,
                annot=False, linewidths=0.5, ax=ax)
    ax.set_title(f"Correlation Heatmap (top {top_n} features)", fontsize=14)
    plt.tight_layout()

    if save:
        path = os.path.join(OUTPUTS_DIR, "correlation_heatmap.png")
        plt.savefig(path, dpi=150)
        log.info("Saved correlation heatmap → %s", path)
    plt.show()
    plt.close()


def plot_feature_importance(model,
                             feature_names: list[str],
                             model_name: str,
                             top_n: int = 20,
                             save: bool = True) -> None:
    """
    Horizontal bar chart for tree-based feature importances.
    WHY: Shows WHICH network traffic attributes the model relies on most –
    critical for explainability and domain expert validation.
    """
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    if not hasattr(model, "feature_importances_"):
        log.warning("%s does not expose feature importances.", model_name)
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.35)))
    colors = sns.color_palette("viridis", top_n)
    ax.barh(top_features[::-1], top_importances[::-1], color=colors[::-1])
    ax.set_xlabel("Importance Score (Gini)")
    ax.set_title(f"Top {top_n} Feature Importances – {model_name}", fontsize=13)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(OUTPUTS_DIR,
                            f"fi_{model_name.replace(' ', '_').lower()}.png")
        plt.savefig(path, dpi=150)
        log.info("Saved feature importance → %s", path)
    plt.show()
    plt.close()


def plot_roc_curves(trained_models: dict,
                    X_test: np.ndarray,
                    y_test: np.ndarray,
                    save: bool = True) -> None:
    """
    Macro-average One-vs-Rest ROC curves for all models.
    WHY: ROC-AUC measures discrimination ability independently of
    decision threshold – important when alert thresholds may be tuned.
    """
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    n_classes = len(np.unique(y_test))
    y_bin = label_binarize(y_test, classes=np.arange(n_classes))

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = sns.color_palette("tab10", len(trained_models))

    for (name, model), color in zip(trained_models.items(), colors):
        if not hasattr(model, "predict_proba"):
            continue
        y_score = model.predict_proba(X_test)

        if n_classes == 2:
            fpr, tpr, _ = roc_curve(y_test, y_score[:, 1])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f"{name} (AUC={roc_auc:.3f})")
        else:
            # Macro average
            all_fpr = np.unique(np.concatenate(
                [roc_curve(y_bin[:, i], y_score[:, i])[0]
                 for i in range(n_classes)]))
            mean_tpr = np.zeros_like(all_fpr)
            for i in range(n_classes):
                fpr_i, tpr_i, _ = roc_curve(y_bin[:, i], y_score[:, i])
                mean_tpr += np.interp(all_fpr, fpr_i, tpr_i)
            mean_tpr /= n_classes
            roc_auc = auc(all_fpr, mean_tpr)
            ax.plot(all_fpr, mean_tpr, color=color, lw=2,
                    label=f"{name} macro-AUC={roc_auc:.3f}")

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves – Model Comparison", fontsize=14)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save:
        path = os.path.join(OUTPUTS_DIR, "roc_curves.png")
        plt.savefig(path, dpi=150)
        log.info("Saved ROC curves → %s", path)
    plt.show()
    plt.close()
