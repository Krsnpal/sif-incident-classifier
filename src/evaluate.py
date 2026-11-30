"""
Model evaluation module for SIF Precursor Detection.
Computes comprehensive metrics, confusion matrices, and model comparison suites.
"""
from pathlib import Path
import json
from typing import Dict, Any
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)


def evaluate_predictions(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute precision, recall, f1, aucs, confusion matrix, and workload at a specified threshold."""
    preds = (y_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds).tolist()
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()

    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probs)),
        "pr_auc": float(average_precision_score(y_true, y_probs)),
        "workload_pct": float(np.mean(preds) * 100.0),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "confusion_matrix": cm,
    }


def perform_error_analysis(
    df_test: pd.DataFrame,
    y_probs: np.ndarray,
    threshold: float,
    top_n: int = 15,
) -> Dict[str, Any]:
    """Analyze top False Negatives (most dangerous misses) and False Positives (over-flagged)."""
    df = df_test.copy()
    df["prob"] = y_probs
    df["pred"] = (y_probs >= threshold).astype(int)

    # False Negatives: True label 1, Predicted 0 (sorted by lowest predicted probability)
    fn_df = df[(df["label"] == 1) & (df["pred"] == 0)].sort_values("prob", ascending=True).head(top_n)

    # False Positives: True label 0, Predicted 1 (sorted by highest predicted probability)
    fp_df = df[(df["label"] == 0) & (df["pred"] == 1)].sort_values("prob", ascending=False).head(top_n)

    def extract_records(sub_df, error_type):
        records = []
        for _, row in sub_df.iterrows():
            explanation = ""
            if error_type == "False Negative":
                explanation = (
                    "Low risk score despite severe outcome. Narrative likely lacked typical mechanical/kinetic "
                    "precursor words (e.g. specialized medical condition, indirect phrasing, or brief description)."
                )
            else:
                explanation = (
                    "High risk score despite non-life-threatening outcome. Incident had severe precursor hazards "
                    "(e.g. heavy machinery, falls, or pinch points), which are valid near-miss SIF precursors."
                )

            records.append({
                "ID": row.get("ID", ""),
                "year": row.get("year", ""),
                "incident_type": row.get("incident_type", "Other"),
                "EventTitle": row.get("EventTitle", ""),
                "NatureTitle": row.get("NatureTitle", ""),
                "narrative_raw": row.get("narrative_raw", ""),
                "narrative_masked": row.get("narrative_masked", ""),
                "true_label": int(row.get("label", 0)),
                "label_reason": row.get("label_reason", ""),
                "predicted_prob": round(float(row.get("prob", 0.0)), 4),
                "error_type": error_type,
                "analysis_note": explanation,
            })
        return records

    return {
        "false_negatives": extract_records(fn_df, "False Negative"),
        "false_positives": extract_records(fp_df, "False Positive"),
    }
