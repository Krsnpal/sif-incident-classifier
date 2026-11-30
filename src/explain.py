"""
Explainability module for SIF Precursor Detection.
Features:
1. Global feature importance: top positive (SIF precursor) and negative (non-SIF) n-grams.
2. Per-narrative word-level scoring and attribution highlighting.
3. Generation of 10 curated flagged examples (with true positives and false positives) from the test set.
"""
from pathlib import Path
import json
import re
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
import joblib

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"


class SIFExplainer:
    def __init__(self, vectorizer=None, model=None):
        if vectorizer is None:
            vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
        if model is None:
            model = joblib.load(MODELS_DIR / "baseline_logreg.joblib")

        self.vectorizer = vectorizer
        self.model = model
        self.feature_names = np.array(vectorizer.get_feature_names_out())
        self.coef = model.coef_[0]
        self.intercept = model.intercept_[0]

    def get_global_top_terms(self, top_k: int = 30) -> Dict[str, List[Dict[str, Any]]]:
        """Extract top positive (SIF precursor) and negative (non-SIF) n-grams."""
        sorted_indices = np.argsort(self.coef)

        negative_idx = sorted_indices[:top_k]
        positive_idx = sorted_indices[-top_k:][::-1]

        positive_terms = [
            {"term": str(self.feature_names[i]), "weight": round(float(self.coef[i]), 4)}
            for i in positive_idx
        ]
        negative_terms = [
            {"term": str(self.feature_names[i]), "weight": round(float(self.coef[i]), 4)}
            for i in negative_idx
        ]

        return {
            "top_sif_precursors": positive_terms,
            "top_non_sif_terms": negative_terms,
        }

    def explain_text(self, text: str, top_words: int = 8) -> Dict[str, Any]:
        """Score an individual narrative and extract token-level contributions."""
        # Clean / prepare text in case raw is passed
        from src.data_prep import load_sif_data  # verify dependencies
        vec = self.vectorizer.transform([text])
        prob = float(self.model.predict_proba(vec)[0, 1])

        # Get non-zero features in this text
        feature_indices = vec.indices
        tfidf_values = vec.data

        contributions = []
        for idx, val in zip(feature_indices, tfidf_values):
            feature_name = self.feature_names[idx]
            weight = self.coef[idx]
            contribution = val * weight
            contributions.append({
                "term": feature_name,
                "weight": float(weight),
                "tfidf": float(val),
                "contribution": float(contribution),
            })

        # Sort by positive contribution
        contributions.sort(key=lambda x: x["contribution"], reverse=True)

        top_triggers = [c for c in contributions if c["contribution"] > 0][:top_words]
        top_mitigators = [c for c in contributions if c["contribution"] < 0][::-1][:top_words]

        # Extract set of words for highlighting
        trigger_words = set()
        for c in top_triggers:
            for word in c["term"].split():
                if len(word) > 2:
                    trigger_words.add(word)

        return {
            "predicted_prob": prob,
            "top_positive_contributions": top_triggers,
            "top_negative_contributions": top_mitigators,
            "trigger_words": list(trigger_words),
        }

    def highlight_narrative_html(self, text: str, trigger_words: List[str]) -> str:
        """Wrap trigger words in glowing danger badges for UI display."""
        if not trigger_words:
            return text

        # Sort trigger words by length descending so longer phrases match first
        pattern_words = sorted([re.escape(w) for w in trigger_words if len(w) > 2], key=len, reverse=True)
        if not pattern_words:
            return text

        pattern = re.compile(rf"\b({'|'.join(pattern_words)})\b", re.IGNORECASE)
        replacement = r'<span style="background-color: rgba(239, 68, 68, 0.25); color: #FCA5A5; padding: 2px 5px; border-radius: 4px; font-weight: 600; border: 1px solid rgba(239, 68, 68, 0.4);">\1</span>'
        return pattern.sub(replacement, text)


def generate_flagged_examples(top_n_examples: int = 10):
    """Pick 10 representative flagged reports from the test split at the high-recall threshold.
    Includes True Positives and at least 2 False Positives, complete with raw narratives and explanations.
    """
    from src.data_prep import load_sif_data
    from src.evaluate import perform_error_analysis

    print("Loading test dataset and models for explainability...")
    df = load_sif_data()
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    explainer = SIFExplainer()
    vectorizer = explainer.vectorizer
    model = explainer.model

    with open(OUTPUTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    threshold = metrics["high_recall_tuning"]["selected_threshold_val"]
    print(f"Using High-Recall Decision Threshold: {threshold:.3f}")

    X_test_vec = vectorizer.transform(test_df["narrative_masked"])
    probs = model.predict_proba(X_test_vec)[:, 1]
    test_df["pred_prob"] = probs
    test_df["flagged"] = (probs >= threshold).astype(int)

    # Save error analysis
    error_analysis = perform_error_analysis(test_df, probs, threshold)
    with open(OUTPUTS_DIR / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(error_analysis, f, indent=2)

    # Save global terms
    global_terms = explainer.get_global_top_terms(35)
    with open(OUTPUTS_DIR / "global_terms.json", "w", encoding="utf-8") as f:
        json.dump(global_terms, f, indent=2)

    # Select 7 True Positives across diverse incident types and 3 False Positives
    flagged_subset = test_df[test_df["flagged"] == 1].copy()

    # True positives: high confidence, diverse incident types
    tp_df = flagged_subset[flagged_subset["label"] == 1]
    incident_types = ["Caught-in/between", "Fall", "Struck-by/against", "Vehicle/transport", "Electrical"]
    selected_tps = []

    for itype in incident_types:
        sub = tp_df[tp_df["incident_type"] == itype].sort_values("pred_prob", ascending=False)
        if not sub.empty:
            selected_tps.append(sub.iloc[0])
            if len(sub) > 1 and len(selected_tps) < 7:
                selected_tps.append(sub.iloc[1])

    # Fill up to 7 TPs if needed
    if len(selected_tps) < 7:
        remaining = tp_df[~tp_df["ID"].isin([r["ID"] for r in selected_tps])].sort_values("pred_prob", ascending=False)
        for _, r in remaining.head(7 - len(selected_tps)).iterrows():
            selected_tps.append(r)

    selected_tps = selected_tps[:7]

    # False Positives: label == 0, but flagged (pred_prob >= threshold)
    fp_df = flagged_subset[flagged_subset["label"] == 0].sort_values("pred_prob", ascending=False)
    selected_fps = [fp_df.iloc[0], fp_df.iloc[1], fp_df.iloc[2]]

    combined_rows = selected_tps + selected_fps
    flagged_records = []

    for i, r in enumerate(combined_rows):
        exp = explainer.explain_text(r["narrative_masked"], top_words=6)
        triggers = exp["trigger_words"]
        highlighted_html = explainer.highlight_narrative_html(r["narrative_raw"], triggers)

        is_tp = int(r["label"]) == 1
        prob = round(float(r["pred_prob"]), 4)

        if is_tp:
            why_flagged = f"High kinetic/mechanical energy precursor: trigger words [{', '.join(triggers[:3])}] indicate severe entrapment or impact hazard."
            case_type = "True Positive"
        else:
            why_flagged = f"Precursor pattern detected [{', '.join(triggers[:3])}]: severe mechanism present (near-miss potential), but hospital records classified injury as non-life-threatening."
            case_type = "False Positive (High Precursor Hazard)"

        flagged_records.append({
            "example_id": int(i + 1),
            "incident_id": str(r.get("ID", "")),
            "year": int(r.get("year", 2020)) if pd.notnull(r.get("year")) else 2020,
            "incident_type": str(r.get("incident_type", "Other")),
            "event_title": str(r.get("EventTitle", "")),
            "nature_title": str(r.get("NatureTitle", "")),
            "true_label": int(r["label"]),
            "true_outcome": "SIF (Amputation / Loss of Eye / Life Threat)" if is_tp else "Other Severe Injury (Non-SIF)",
            "predicted_prob": float(prob),
            "case_type": str(case_type),
            "trigger_words": str(", ".join(triggers)),
            "why_flagged": str(why_flagged),
            "narrative_raw": str(r["narrative_raw"]),
            "narrative_highlighted_html": str(highlighted_html),
        })

    flagged_df = pd.DataFrame(flagged_records)
    flagged_df.to_csv(OUTPUTS_DIR / "flagged_examples.csv", index=False)
    with open(OUTPUTS_DIR / "flagged_examples.json", "w", encoding="utf-8") as f:
        json.dump(flagged_records, f, indent=2)

    print(f"Successfully generated {len(flagged_records)} flagged examples and saved to {OUTPUTS_DIR / 'flagged_examples.csv'}")
    return flagged_records


if __name__ == "__main__":
    generate_flagged_examples()
