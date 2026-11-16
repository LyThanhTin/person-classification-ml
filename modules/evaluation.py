"""Shared evaluation and validation-threshold selection utilities."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, precision_recall_curve,
)


def find_best_f1_threshold(y_true, probability_person):
    """Choose a P(Person) threshold on validation data only."""
    y_true = np.asarray(y_true).reshape(-1)
    probabilities = np.asarray(probability_person).reshape(-1)
    if len(np.unique(y_true)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])


def evaluate_binary_classifier(y_true, y_pred, probability_person=None):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal lengths.")
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }
    if probability_person is not None:
        probability_person = np.asarray(probability_person).reshape(-1)
        if len(probability_person) != len(y_true):
            raise ValueError("Probability and label counts must match.")
        metrics["brier_score"] = float(brier_score_loss(y_true, probability_person))
        metrics["roc_auc"] = float(roc_auc_score(y_true, probability_person)) if len(np.unique(y_true)) > 1 else float("nan")
    return metrics
