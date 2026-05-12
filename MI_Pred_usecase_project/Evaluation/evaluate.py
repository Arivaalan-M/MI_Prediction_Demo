# Evaluation/evaluate.py
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve
from pathlib import Path

def evaluate_model_metrics(y_true, y_pred, y_proba=None, prefix="model", out_dir="results/temp_eval"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    metrics = {}
    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["precision"] = float(precision_score(y_true, y_pred, zero_division=0))
    metrics["recall"] = float(recall_score(y_true, y_pred, zero_division=0))
    metrics["f1"] = float(f1_score(y_true, y_pred, zero_division=0))
    if y_proba is not None:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
        except Exception:
            metrics["roc_auc"] = None
    else:
        metrics["roc_auc"] = None

    # Confusion matrix plot
    cm = confusion_matrix(y_true, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{prefix} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    cm_path = Path(out_dir) / f"{prefix}_confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()

    # ROC curve if proba present
    roc_path = None
    if y_proba is not None:
        try:
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            plt.figure()
            plt.plot(fpr, tpr)
            plt.plot([0,1], [0,1], "--", linewidth=0.8)
            plt.title(f"{prefix} - ROC curve (AUC={metrics.get('roc_auc')})")
            plt.xlabel("FPR")
            plt.ylabel("TPR")
            roc_path = Path(out_dir) / f"{prefix}_roc.png"
            plt.savefig(roc_path)
            plt.close()
        except Exception:
            roc_path = None

    # Return metrics and paths
    metrics["confusion_matrix_img"] = str(cm_path)
    metrics["roc_img"] = str(roc_path) if roc_path else None
    metrics["classification_report"] = classification_report(y_true, y_pred, output_dict=True)
    return metrics
