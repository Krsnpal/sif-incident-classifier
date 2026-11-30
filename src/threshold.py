"""
Threshold analysis and workload optimization module for SIF Precursor Detection.
Computes threshold curves, workload vs recall trade-offs, and optimal operating points.
"""
from typing import Dict, Any, List
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix


def sweep_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    num_steps: int = 100,
) -> List[Dict[str, float]]:
    """Sweep decision thresholds from 0.01 to 0.99.

    Args:
        y_true: Ground truth binary labels.
        probs: Predicted probability of SIF precursor (class 1).
        num_steps: Number of threshold evaluation points.

    Returns:
        List of dictionaries with threshold, precision, recall, f1, and workload_pct.
    """
    thresholds = np.linspace(0.01, 0.99, num_steps)
    results = []

    for t in thresholds:
        preds = (probs >= t).astype(int)
        rec = float(recall_score(y_true, preds, zero_division=0))
        prec = float(precision_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        workload = float(np.mean(preds) * 100.0)

        results.append({
            "threshold": round(float(t), 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "workload_pct": round(workload, 2),
        })

    return results


def find_target_recall_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    target_recall: float = 0.95,
) -> Dict[str, Any]:
    """Find the threshold on validation split that achieves >= target_recall with highest precision.

    Args:
        y_val: Validation ground truth.
        val_probs: Validation predicted probabilities.
        target_recall: Target recall threshold (e.g. 0.95).

    Returns:
        Dictionary containing chosen threshold and its validation metrics.
    """
    thresholds = np.linspace(0.01, 0.99, 500)
    best_thresh = 0.5
    best_prec = -1.0
    best_rec = 0.0

    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        rec = float(recall_score(y_val, preds, zero_division=0))
        prec = float(precision_score(y_val, preds, zero_division=0))

        if rec >= target_recall:
            if prec > best_prec:
                best_prec = prec
                best_thresh = float(t)
                best_rec = rec

    preds = (val_probs >= best_thresh).astype(int)
    cm = confusion_matrix(y_val, preds).tolist()

    return {
        "target_recall": target_recall,
        "selected_threshold": best_thresh,
        "precision": best_prec,
        "recall": best_rec,
        "f1": float(f1_score(y_val, preds, zero_division=0)),
        "workload_pct": float(np.mean(preds) * 100.0),
        "confusion_matrix": cm,
    }
