"""
Training module for SIF Precursor Detection baselines.
Trains:
1. TF-IDF + Logistic Regression (tuned C, class_weight='balanced')
2. TF-IDF + Linear SVM (Calibrated via Platt scaling)
3. Leakage comparison model (Logistic Regression trained on narrative_clean)
Saves models, vectorizer, and evaluation metrics.
"""
from pathlib import Path
import json
import time
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

from src.data_prep import load_sif_data

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def train_baselines():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("STEP 1: Loading Dataset")
    print("=" * 60)
    df = load_sif_data()

    train_mask = df["split"] == "train"
    val_mask = df["split"] == "val"
    test_mask = df["split"] == "test"

    y_train = df.loc[train_mask, "label"].values
    y_val = df.loc[val_mask, "label"].values
    y_test = df.loc[test_mask, "label"].values

    print(f"Train samples: {len(y_train):,} | SIF rate: {y_train.mean():.2%}")
    print(f"Val samples:   {len(y_val):,} | SIF rate: {y_val.mean():.2%}")
    print(f"Test samples:  {len(y_test):,} | SIF rate: {y_test.mean():.2%}")

    # =========================================================================
    # 1. Main Model Pipeline on narrative_masked (LEAK-FREE)
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 2: Fitting TF-IDF Vectorizer on Train Split (narrative_masked)")
    print("=" * 60)
    t0 = time.time()
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3,
        max_features=200000,
        strip_accents="unicode",
        norm="l2",
    )
    X_train_vec = vectorizer.fit_transform(df.loc[train_mask, "narrative_masked"])
    X_val_vec = vectorizer.transform(df.loc[val_mask, "narrative_masked"])
    X_test_vec = vectorizer.transform(df.loc[test_mask, "narrative_masked"])

    print(f"TF-IDF fitted in {time.time() - t0:.2f}s")
    print(f"Vocabulary size: {len(vectorizer.vocabulary_):,} features")

    # Save vectorizer
    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.joblib")
    print(f"Saved vectorizer to {MODELS_DIR / 'tfidf_vectorizer.joblib'}")

    # =========================================================================
    # 2. Tune and Train Logistic Regression
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 3: Tuning & Training Logistic Regression (class_weight='balanced')")
    print("=" * 60)
    best_c = 1.0
    best_val_prauc = -1.0
    c_candidates = [0.1, 0.5, 1.0, 2.0, 5.0]

    for c in c_candidates:
        lr_tune = LogisticRegression(
            C=c,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=42,
            n_jobs=-1,
        )
        lr_tune.fit(X_train_vec, y_train)
        val_probs = lr_tune.predict_proba(X_val_vec)[:, 1]
        val_prauc = average_precision_score(y_val, val_probs)
        print(f"  C={c:4.1f} | Val PR-AUC: {val_prauc:.4f}")
        if val_prauc > best_val_prauc:
            best_val_prauc = val_prauc
            best_c = c

    print(f"Optimal C selected: {best_c} (Val PR-AUC: {best_val_prauc:.4f})")
    logreg = LogisticRegression(
        C=best_c,
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
        n_jobs=-1,
    )
    logreg.fit(X_train_vec, y_train)
    joblib.dump(logreg, MODELS_DIR / "baseline_logreg.joblib")
    print(f"Saved Logistic Regression model to {MODELS_DIR / 'baseline_logreg.joblib'}")

    # =========================================================================
    # 3. Train Calibrated Linear SVM
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 4: Training Calibrated Linear SVM")
    print("=" * 60)
    base_svm = LinearSVC(
        C=0.5,
        class_weight="balanced",
        random_state=42,
        max_iter=2000,
        dual=False,
    )
    calibrated_svm = CalibratedClassifierCV(estimator=base_svm, cv=3, method="sigmoid")
    calibrated_svm.fit(X_train_vec, y_train)
    joblib.dump(calibrated_svm, MODELS_DIR / "baseline_calibrated_svm.joblib")
    print(f"Saved Calibrated Linear SVM to {MODELS_DIR / 'baseline_calibrated_svm.joblib'}")

    # =========================================================================
    # 4. Label Leakage Experiment (narrative_clean WITH outcome words)
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 5: Running Label Leakage Experiment (narrative_clean)")
    print("=" * 60)
    vec_clean = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3,
        max_features=200000,
        strip_accents="unicode",
        norm="l2",
    )
    X_train_clean = vec_clean.fit_transform(df.loc[train_mask, "narrative_clean"])
    X_val_clean = vec_clean.transform(df.loc[val_mask, "narrative_clean"])
    X_test_clean = vec_clean.transform(df.loc[test_mask, "narrative_clean"])

    logreg_leaky = LogisticRegression(
        C=best_c,
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=42,
        n_jobs=-1,
    )
    logreg_leaky.fit(X_train_clean, y_train)
    joblib.dump(logreg_leaky, MODELS_DIR / "logreg_leaky.joblib")
    joblib.dump(vec_clean, MODELS_DIR / "tfidf_clean_vectorizer.joblib")

    # =========================================================================
    # 5. Evaluate on Validation and Test Sets
    # =========================================================================
    print("\n" + "=" * 60)
    print("STEP 6: Evaluating Models & Threshold Tuning")
    print("=" * 60)

    val_probs_lr = logreg.predict_proba(X_val_vec)[:, 1]
    test_probs_lr = logreg.predict_proba(X_test_vec)[:, 1]

    val_probs_svm = calibrated_svm.predict_proba(X_val_vec)[:, 1]
    test_probs_svm = calibrated_svm.predict_proba(X_test_vec)[:, 1]

    val_probs_leaky = logreg_leaky.predict_proba(X_val_clean)[:, 1]
    test_probs_leaky = logreg_leaky.predict_proba(X_test_clean)[:, 1]

    # Evaluate at default 0.5 threshold
    def compute_metrics(y_true, probs, threshold=0.5):
        preds = (probs >= threshold).astype(int)
        cm = confusion_matrix(y_true, preds).tolist()
        return {
            "threshold": float(threshold),
            "precision": float(precision_score(y_true, preds, zero_division=0)),
            "recall": float(recall_score(y_true, preds, zero_division=0)),
            "f1": float(f1_score(y_true, preds, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, probs)),
            "pr_auc": float(average_precision_score(y_true, probs)),
            "confusion_matrix": cm,
            "workload_pct": float(np.mean(preds) * 100),
        }

    metrics = {
        "dataset_stats": {
            "total_samples": int(len(df)),
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "test_samples": int(len(y_test)),
            "overall_sif_rate": float(df["label"].mean()),
            "train_sif_rate": float(y_train.mean()),
            "test_sif_rate": float(y_test.mean()),
        },
        "default_threshold_0_5": {
            "logreg_test": compute_metrics(y_test, test_probs_lr, 0.5),
            "svm_test": compute_metrics(y_test, test_probs_svm, 0.5),
            "leaky_test": compute_metrics(y_test, test_probs_leaky, 0.5),
        },
    }

    # High-Recall Threshold Selection on VAL set for target recall >= 95%
    print("Finding High-Recall Threshold (target recall >= 0.95 on VAL)...")
    thresholds = np.linspace(0.01, 0.99, 100)
    thresh_table = []
    best_thresh_95 = 0.5
    best_prec_at_95 = -1.0

    for t in thresholds:
        v_preds = (val_probs_lr >= t).astype(int)
        rec = float(recall_score(y_val, v_preds, zero_division=0))
        prec = float(precision_score(y_val, v_preds, zero_division=0))
        f1 = float(f1_score(y_val, v_preds, zero_division=0))
        workload = float(np.mean(v_preds) * 100)

        thresh_table.append({
            "threshold": round(float(t), 3),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "workload_pct": round(workload, 2),
        })

        if rec >= 0.95 and prec > best_prec_at_95:
            best_prec_at_95 = prec
            best_thresh_95 = float(t)

    metrics["high_recall_tuning"] = {
        "target_recall": 0.95,
        "selected_threshold_val": best_thresh_95,
        "val_metrics_at_selected_threshold": compute_metrics(y_val, val_probs_lr, best_thresh_95),
        "test_metrics_at_selected_threshold": compute_metrics(y_test, test_probs_lr, best_thresh_95),
    }

    print(f"Optimal High-Recall Threshold: {best_thresh_95:.3f}")
    test_at_sel = metrics["high_recall_tuning"]["test_metrics_at_selected_threshold"]
    print(f"  Test Recall:    {test_at_sel['recall']:.2%}")
    print(f"  Test Precision: {test_at_sel['precision']:.2%}")
    print(f"  Test F1:        {test_at_sel['f1']:.4f}")
    print(f"  Test Workload:  {test_at_sel['workload_pct']:.2f}% of all reports")

    # Generate curves data for plotting
    fpr, tpr, roc_thresh = roc_curve(y_test, test_probs_lr)
    precision_curve, recall_curve, pr_thresh = precision_recall_curve(y_test, test_probs_lr)

    fpr_svm, tpr_svm, _ = roc_curve(y_test, test_probs_svm)
    prec_svm, rec_svm, _ = precision_recall_curve(y_test, test_probs_svm)

    fpr_leak, tpr_leak, _ = roc_curve(y_test, test_probs_leaky)
    prec_leak, rec_leak, _ = precision_recall_curve(y_test, test_probs_leaky)

    # Subsample curves to 200 points for fast UI rendering
    def subsample(arr1, arr2, n=200):
        if len(arr1) <= n:
            return arr1.tolist(), arr2.tolist()
        indices = np.linspace(0, len(arr1) - 1, n, dtype=int)
        return arr1[indices].tolist(), arr2[indices].tolist()

    sub_fpr, sub_tpr = subsample(fpr, tpr)
    sub_rec, sub_prec = subsample(recall_curve, precision_curve)

    sub_fpr_svm, sub_tpr_svm = subsample(fpr_svm, tpr_svm)
    sub_rec_svm, sub_prec_svm = subsample(rec_svm, prec_svm)

    sub_fpr_leak, sub_tpr_leak = subsample(fpr_leak, tpr_leak)
    sub_rec_leak, sub_prec_leak = subsample(rec_leak, prec_leak)

    plots_data = {
        "roc_curve": {
            "logreg": {"fpr": sub_fpr, "tpr": sub_tpr, "auc": float(roc_auc_score(y_test, test_probs_lr))},
            "svm": {"fpr": sub_fpr_svm, "tpr": sub_tpr_svm, "auc": float(roc_auc_score(y_test, test_probs_svm))},
            "leaky": {"fpr": sub_fpr_leak, "tpr": sub_tpr_leak, "auc": float(roc_auc_score(y_test, test_probs_leaky))},
        },
        "pr_curve": {
            "logreg": {"recall": sub_rec, "precision": sub_prec, "prauc": float(average_precision_score(y_test, test_probs_lr))},
            "svm": {"recall": sub_rec_svm, "precision": sub_prec_svm, "prauc": float(average_precision_score(y_test, test_probs_svm))},
            "leaky": {"recall": sub_rec_leak, "precision": sub_prec_leak, "prauc": float(average_precision_score(y_test, test_probs_leaky))},
        },
    }

    # Save outputs
    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(OUTPUTS_DIR / "plots_data.json", "w", encoding="utf-8") as f:
        json.dump(plots_data, f, indent=2)

    with open(OUTPUTS_DIR / "threshold_table.json", "w", encoding="utf-8") as f:
        json.dump(thresh_table, f, indent=2)

    import pandas as pd
    pd.DataFrame(thresh_table).to_csv(OUTPUTS_DIR / "threshold_table.csv", index=False)

    print(f"\nAll metrics & plots saved to {OUTPUTS_DIR}")
    return metrics, best_thresh_95


if __name__ == "__main__":
    train_baselines()
