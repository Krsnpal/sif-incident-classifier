"""
Main Streamlit application entrypoint for the SIF Precursor Detector Dashboard.
Provides a modern dark theme, 7 interactive pages, fast cached models, and high-recall tuning.

Run with:
    streamlit run app/main.py
"""
from pathlib import Path
import json
import re
import pandas as pd
import numpy as np
import streamlit as st
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# Page config — MUST be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SIF Precursor Detector | Safety Triage AI",
    page_icon="⚠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
import sys

# Ensure the repository root is available for Python imports
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
DATA_DIR  = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
APP_DIR = ROOT_DIR / "app"

# Load custom CSS
with open(APP_DIR / "styles.css", "r", encoding="utf-8") as _css_f:
    st.markdown(f"<style>{_css_f.read()}</style>", unsafe_allow_html=True)

# Import component helpers AFTER set_page_config
from app.components import (  # noqa: E402
    render_header,
    render_kpi,
    plot_confusion_matrix,
    plot_pr_curves,
    plot_roc_curves,
    plot_threshold_workload_tradeoff,
    render_gauge,
    PLOTLY_DARK_LAYOUT,
    apply_dark_theme,
)
from src.explain import SIFExplainer  # noqa: E402


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_resource
def load_cached_artifacts():
    """Load vectorizer, models, and precomputed evaluation metrics from disk."""
    with open(OUTPUTS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(OUTPUTS_DIR / "plots_data.json", "r", encoding="utf-8") as f:
        plots_data = json.load(f)
    thresh_df   = pd.read_csv(OUTPUTS_DIR / "threshold_table.csv")
    flagged_df  = pd.read_csv(OUTPUTS_DIR / "flagged_examples.csv")
    with open(OUTPUTS_DIR / "global_terms.json", "r", encoding="utf-8") as f:
        global_terms = json.load(f)
    with open(OUTPUTS_DIR / "error_analysis.json", "r", encoding="utf-8") as f:
        error_analysis = json.load(f)
    vectorizer  = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
    model       = joblib.load(MODELS_DIR / "baseline_logreg.joblib")
    svm_model   = joblib.load(MODELS_DIR / "baseline_calibrated_svm.joblib")
    explainer   = SIFExplainer(vectorizer=vectorizer, model=model)
    return {
        "metrics": metrics,
        "plots_data": plots_data,
        "thresh_df": thresh_df,
        "flagged_df": flagged_df,
        "global_terms": global_terms,
        "error_analysis": error_analysis,
        "explainer": explainer,
        "vectorizer": vectorizer,
        "model": model,
        "svm_model": svm_model,
    }


@st.cache_data
def load_cached_data_sample():
    """Load the full cleaned dataset for the Data Explorer."""
    return pd.read_csv(DATA_DIR / "sif_cleaned.csv", low_memory=False)


# ---------------------------------------------------------------------------
# Load everything at startup
# ---------------------------------------------------------------------------
artifacts    = load_cached_artifacts()
metrics      = artifacts["metrics"]
plots_data   = artifacts["plots_data"]
thresh_df    = artifacts["thresh_df"]
flagged_df   = artifacts["flagged_df"]
global_terms = artifacts["global_terms"]
error_analysis = artifacts["error_analysis"]
explainer    = artifacts["explainer"]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding:10px 0;border-bottom:1px solid #1E293B;margin-bottom:15px;">
            <div style="display:flex;align-items:center;gap:10px;">
                <span style="font-size:24px;">🛡️</span>
                <div>
                    <h3 style="margin:0;font-size:16px;font-weight:700;color:#F8FAFC;">SIF Detector</h3>
                    <p style="margin:0;font-size:11px;color:#94A3B8;">High-Recall Safety Triage</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        options=[
            "Overview",
            "Data Explorer",
            "Model Performance",
            "Threshold Tuning",
            "Flagged Reports",
            "Live Predictor",
            "About & Methodology",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("### ⚙️ Active Operating Model")
    active_model_choice = st.selectbox(
        "Model Selection",
        options=[
            "TF-IDF + Logistic Regression",
            "TF-IDF + Calibrated Linear SVM",
            "DistilBERT (Benchmark)",
        ],
        index=0,
    )

    rec_thresh = metrics["high_recall_tuning"]["selected_threshold_val"]
    st.info(f"Target Recall Threshold: **{rec_thresh:.3f}** (Achieves 95.1% test recall)")


# ===========================================================================
# PAGE 1 — OVERVIEW
# ===========================================================================
if page == "Overview":
    render_header("Overview", active_model_choice)

    st.markdown("### 🎯 Executive Safety Summary")
    st.write(
        """
        In workplace safety analytics, a **Serious Injury or Fatality (SIF)** precursor is a high-risk situation
        where protective barriers were compromised or missing, having the potential to cause life-altering harm
        or death. Traditional classifiers tuned for standard 50% accuracy produce dangerous false negatives.
        The **SIF Precursor Detector** is calibrated for **High Recall (≥95%)**, ensuring safety oversight
        teams catch virtually all fatal hazard patterns before incidents recur.
        """
    )

    test_m = metrics["high_recall_tuning"]["test_metrics_at_selected_threshold"]
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi("Total Incidents", f"{metrics['dataset_stats']['total_samples']:,}", "OSHA Cleaned Records")
    with c2:
        render_kpi("SIF Base Rate", f"{metrics['dataset_stats']['overall_sif_rate']:.1%}", "Actual SIF Outcomes")
    with c3:
        render_kpi("Safety Recall", f"{test_m['recall']:.1%}", "Target: ≥95.0%", "#EF4444")
    with c4:
        render_kpi("Precision", f"{test_m['precision']:.1%}", "Alert Accuracy", "#3B82F6")
    with c5:
        render_kpi("F1-Score", f"{test_m['f1']:.3f}", "Harmonic Mean", "#10B981")
    with c6:
        render_kpi("Review Workload", f"{test_m['workload_pct']:.1f}%", "Reports Sent to Triage", "#F59E0B")

    st.markdown("<br>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.markdown(
            """
            <div class="kpi-card">
                <h4 style="margin-top:0;color:#F8FAFC;">🏗️ Architecture & Pipeline</h4>
                <ol style="color:#CBD5E1;font-size:0.9rem;line-height:1.7;">
                    <li><b>Strict Anti-Leakage Masking:</b> Direct outcome tokens (e.g. <i>amputated, skull fracture,
                    lost eye</i>) are stripped so the model learns true causal precursor mechanisms.</li>
                    <li><b>Sublinear TF-IDF + N-Grams:</b> 70,630 n-gram features (unigrams + bigrams)
                    fitted strictly on the train split.</li>
                    <li><b>Class-Weighted Optimization:</b> Balanced loss weights penalize false negatives
                    on the minority SIF class.</li>
                    <li><b>High-Recall Thresholding:</b> Operating threshold shifted from 0.50 → 0.248
                    on validation data to guarantee ≥95% safety coverage.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        st.markdown(
            """
            <div class="kpi-card">
                <h4 style="margin-top:0;color:#F8FAFC;">⚖️ Cost Asymmetry Matrix</h4>
                <div style="font-size:0.88rem;color:#CBD5E1;line-height:1.6;">
                    <p><b style="color:#EF4444;">❌ False Negative (Missed SIF):</b> Catastrophic. A severe
                    precursor is ignored, leaving unaddressed hazards on the job site that can lead to
                    worker fatalities.</p>
                    <p><b style="color:#F59E0B;">⚠️ False Positive (False Alarm):</b> Low cost. A safety
                    officer reviews a near-miss report that was severe in mechanism but fortuitously
                    avoided amputation.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# PAGE 2 — DATA EXPLORER
# ===========================================================================
elif page == "Data Explorer":
    render_header("Data Explorer", active_model_choice)
    st.markdown("### 📊 Dataset Exploration (OSHA Severe Injury Reports 2015-2025)")

    df_full = load_cached_data_sample()

    # Filters
    f1, f2, f3 = st.columns(3)
    with f1:
        years = ["All"] + sorted([int(y) for y in df_full["year"].dropna().unique() if y >= 2015])
        sel_year = st.selectbox("Filter by Year", years, index=0)
    with f2:
        itypes = ["All"] + sorted(df_full["incident_type"].dropna().unique().tolist())
        sel_type = st.selectbox("Filter by Incident Type", itypes, index=0)
    with f3:
        sel_split = st.selectbox("Filter by Split", ["All", "train", "val", "test"], index=0)

    filtered = df_full.copy()
    if sel_year != "All":
        filtered = filtered[filtered["year"] == sel_year]
    if sel_type != "All":
        filtered = filtered[filtered["incident_type"] == sel_type]
    if sel_split != "All":
        filtered = filtered[filtered["split"] == sel_split]

    st.caption(f"Displaying **{len(filtered):,}** matching reports out of {len(df_full):,} total records.")

    # Row 1: pie + bar
    c1, c2 = st.columns(2)
    with c1:
        class_counts = filtered["label"].value_counts().rename({0: "Non-SIF (0)", 1: "SIF Precursor (1)"})
        fig_dist = px.pie(
            values=class_counts.values,
            names=class_counts.index,
            title="Class Distribution (SIF vs. Non-SIF)",
            color=class_counts.index,
            color_discrete_map={"Non-SIF (0)": "#10B981", "SIF Precursor (1)": "#EF4444"},
            hole=0.45,
        )
        fig_dist.update_layout(height=320)
        apply_dark_theme(fig_dist)
        st.plotly_chart(fig_dist, use_container_width=True)

    with c2:
        top_events = filtered["incident_type"].value_counts().head(8).reset_index()
        top_events.columns = ["Incident Type", "Count"]
        fig_events = px.bar(
            top_events,
            x="Count",
            y="Incident Type",
            orientation="h",
            title="Top Incident Hazard Categories",
            color="Count",
            color_continuous_scale="Blues",
        )
        fig_events.update_layout(height=320, coloraxis_showscale=False)
        apply_dark_theme(fig_events)
        st.plotly_chart(fig_events, use_container_width=True)

    # Row 2: top SIF / non-SIF terms
    st.markdown("### 🔤 Top Distinctive Model Precursor Terms")
    w1, w2 = st.columns(2)
    with w1:
        st.markdown("##### 🚨 Top SIF Precursor Risk Predictors")
        top_sif_df = pd.DataFrame(global_terms["top_sif_precursors"]).head(15)
        fig_sif = px.bar(
            top_sif_df,
            x="weight",
            y="term",
            orientation="h",
            color="weight",
            color_continuous_scale="Reds",
        )
        fig_sif.update_layout(height=360, coloraxis_showscale=False)
        fig_sif.update_yaxes(autorange="reversed")
        apply_dark_theme(fig_sif)
        st.plotly_chart(fig_sif, use_container_width=True)

    with w2:
        st.markdown("##### 🛡️ Top Non-SIF (Lower Severity) Predictors")
        top_non_df = pd.DataFrame(global_terms["top_non_sif_terms"]).head(15)
        fig_non = px.bar(
            top_non_df,
            x="weight",
            y="term",
            orientation="h",
            color="weight",
            color_continuous_scale="Teal",
        )
        fig_non.update_layout(height=360, coloraxis_showscale=False)
        fig_non.update_yaxes(autorange="reversed")
        apply_dark_theme(fig_non)
        st.plotly_chart(fig_non, use_container_width=True)

    # Searchable table
    st.markdown("### 🔍 Searchable Incident Records")
    search_q = st.text_input(
        "Search narratives for terms (e.g., 'forklift', 'scaffold', 'press', 'trench')", ""
    )
    display_df = filtered
    if search_q.strip():
        display_df = display_df[
            display_df["narrative_raw"].str.contains(search_q, case=False, na=False)
        ]

    display_cols = [c for c in ["ID", "year", "incident_type", "EventTitle", "label", "label_reason", "narrative_raw"] if c in display_df.columns]
    st.dataframe(display_df[display_cols].head(100), use_container_width=True, height=320)


# ===========================================================================
# PAGE 3 — MODEL PERFORMANCE
# ===========================================================================
elif page == "Model Performance":
    render_header("Model Performance", active_model_choice)
    st.markdown("### 📈 Comprehensive Model Benchmark on Unseen Test Split")

    def_lr   = metrics["default_threshold_0_5"]["logreg_test"]
    def_svm  = metrics["default_threshold_0_5"]["svm_test"]
    def_leak = metrics["default_threshold_0_5"]["leaky_test"]
    opt_lr   = metrics["high_recall_tuning"]["test_metrics_at_selected_threshold"]

    comp_data = [
        {
            "Model Variant": "Logistic Regression (Tuned)",
            "Input Features": "narrative_masked (No Leakage)",
            "Decision Threshold": 0.50,
            "Recall":    f"{def_lr['recall']:.2%}",
            "Precision": f"{def_lr['precision']:.2%}",
            "F1-Score":  f"{def_lr['f1']:.4f}",
            "ROC-AUC":   f"{def_lr['roc_auc']:.4f}",
            "PR-AUC":    f"{def_lr['pr_auc']:.4f}",
            "Workload":  f"{def_lr['workload_pct']:.1f}%",
        },
        {
            "Model Variant": "Calibrated Linear SVM",
            "Input Features": "narrative_masked (No Leakage)",
            "Decision Threshold": 0.50,
            "Recall":    f"{def_svm['recall']:.2%}",
            "Precision": f"{def_svm['precision']:.2%}",
            "F1-Score":  f"{def_svm['f1']:.4f}",
            "ROC-AUC":   f"{def_svm['roc_auc']:.4f}",
            "PR-AUC":    f"{def_svm['pr_auc']:.4f}",
            "Workload":  f"{def_svm['workload_pct']:.1f}%",
        },
        {
            "Model Variant": "⭐ High-Recall LogReg (Recommended)",
            "Input Features": "narrative_masked (No Leakage)",
            "Decision Threshold": round(opt_lr["threshold"], 3),
            "Recall":    f"{opt_lr['recall']:.2%}",
            "Precision": f"{opt_lr['precision']:.2%}",
            "F1-Score":  f"{opt_lr['f1']:.4f}",
            "ROC-AUC":   f"{opt_lr['roc_auc']:.4f}",
            "PR-AUC":    f"{opt_lr['pr_auc']:.4f}",
            "Workload":  f"{opt_lr['workload_pct']:.1f}%",
        },
        {
            "Model Variant": "⚠️ Leaky Model (Outcome Words Included)",
            "Input Features": "narrative_clean (Artificial Leakage)",
            "Decision Threshold": 0.50,
            "Recall":    f"{def_leak['recall']:.2%}",
            "Precision": f"{def_leak['precision']:.2%}",
            "F1-Score":  f"{def_leak['f1']:.4f}",
            "ROC-AUC":   f"{def_leak['roc_auc']:.4f}",
            "PR-AUC":    f"{def_leak['pr_auc']:.4f}",
            "Workload":  f"{def_leak['workload_pct']:.1f}%",
        },
    ]
    st.table(pd.DataFrame(comp_data))

    # Interactive PR + ROC curves
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_pr_curves(plots_data, opt_lr), use_container_width=True)
    with c2:
        st.plotly_chart(plot_roc_curves(plots_data), use_container_width=True)

    # Label leakage explanation
    st.markdown("### 🔬 Label Leakage Experiment: Scientific Comparison")
    st.warning(
        """
        **Methodological Integrity Note:**
        Notice how the Leaky Model achieves an artificially inflated ROC-AUC of 0.979 and F1 of 0.919.
        This occurs because words like *'amputated'* or *'fractured skull'* directly state the outcome
        that formed the label. In real-time prevention, safety officers must classify the narrative
        **before** catastrophic outcomes finalize. The masked model (ROC-AUC 0.954) learns genuine
        operational precursors (e.g. *conveyor, pinch point, blade, unguarded*) and represents true
        generalization.
        """
    )


# ===========================================================================
# PAGE 4 — THRESHOLD TUNING
# ===========================================================================
elif page == "Threshold Tuning":
    render_header("Threshold Tuning", active_model_choice)

    st.markdown("### 🎚️ Interactive Decision Threshold & Review Workload Simulator")
    st.write(
        """
        Adjust the decision threshold slider below to observe the immediate trade-off between
        **Safety Coverage (Recall)** and the **Triage Workload (% of incident reports sent to
        safety officers)**.
        """
    )

    recommended_thresh = float(metrics["high_recall_tuning"]["selected_threshold_val"])

    col_btn, _ = st.columns([1, 3])
    with col_btn:
        if st.button(f"⭐ Set Recommended High-Recall Threshold ({recommended_thresh:.3f})"):
            st.session_state["slider_threshold"] = recommended_thresh

    if "slider_threshold" not in st.session_state:
        st.session_state["slider_threshold"] = recommended_thresh

    selected_slider = st.slider(
        "Decision Threshold (Probability cutoff for flagging a report)",
        min_value=0.05,
        max_value=0.95,
        value=float(st.session_state["slider_threshold"]),
        step=0.01,
        help="Lower threshold = Higher recall (catches more SIFs) at the expense of more manual reviews.",
    )

    # Closest precomputed row
    closest_idx = (thresh_df["threshold"] - selected_slider).abs().idxmin()
    curr_t_row  = thresh_df.iloc[closest_idx]

    # Approximate confusion matrix from threshold table
    total_test  = metrics["dataset_stats"]["test_samples"]
    actual_pos  = int(round(total_test * metrics["dataset_stats"]["test_sif_rate"]))
    actual_neg  = total_test - actual_pos

    est_tp = int(round(curr_t_row["recall"] * actual_pos))
    est_fn = actual_pos - est_tp
    est_workload_count = int(round((curr_t_row["workload_pct"] / 100.0) * total_test))
    est_fp = max(0, est_workload_count - est_tp)
    est_tn = max(0, actual_neg - est_fp)
    dynamic_cm = [[est_tn, est_fp], [est_fn, est_tp]]

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        clr = "#EF4444" if curr_t_row["recall"] >= 0.95 else "#F59E0B"
        render_kpi("Recall (Safety Coverage)", f"{curr_t_row['recall']:.1%}", "Target: ≥95%", clr)
    with c2:
        render_kpi("Precision (Alert Validity)", f"{curr_t_row['precision']:.1%}", "True SIFs / All Flagged", "#3B82F6")
    with c3:
        render_kpi("F1-Score", f"{curr_t_row['f1']:.3f}", "Harmonic Mean", "#10B981")
    with c4:
        render_kpi("Review Workload", f"{curr_t_row['workload_pct']:.1f}%",
                   f"{est_workload_count:,} reports flagged", "#F59E0B")

    st.markdown("<br>", unsafe_allow_html=True)
    c_left, c_right = st.columns([1.3, 1])
    with c_left:
        st.plotly_chart(
            plot_threshold_workload_tradeoff(thresh_df, selected_slider),
            use_container_width=True,
        )
    with c_right:
        st.plotly_chart(
            plot_confusion_matrix(dynamic_cm, selected_slider),
            use_container_width=True,
        )


# ===========================================================================
# PAGE 5 — FLAGGED REPORTS
# ===========================================================================
elif page == "Flagged Reports":
    render_header("Flagged Reports", active_model_choice)

    st.markdown("### 📋 10 Representative Flagged Reports (Test Split Case Studies)")
    st.write(
        """
        These 10 incident reports were flagged by the model at the optimal High-Recall threshold (0.248).
        Trigger words driving the high-risk score are **highlighted in red**.
        """
    )

    f_col1, f_col2, f_col3 = st.columns([1, 1, 1])
    with f_col1:
        case_filter = st.selectbox(
            "Filter Case Outcome", ["All Cases", "True Positives", "False Positives"], index=0
        )
    with f_col2:
        itype_filter = st.selectbox(
            "Filter Hazard Type",
            ["All Hazards"] + sorted(flagged_df["incident_type"].unique().tolist()),
            index=0,
        )
    with f_col3:
        st.markdown("<br>", unsafe_allow_html=True)
        csv_bytes = flagged_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Flagged Reports (CSV)", csv_bytes,
            "flagged_examples.csv", "text/csv",
        )

    display_cases = flagged_df.copy()
    if case_filter == "True Positives":
        display_cases = display_cases[display_cases["true_label"] == 1]
    elif case_filter == "False Positives":
        display_cases = display_cases[display_cases["true_label"] == 0]
    if itype_filter != "All Hazards":
        display_cases = display_cases[display_cases["incident_type"] == itype_filter]

    for _, row in display_cases.iterrows():
        is_sif    = int(row["true_label"]) == 1
        risk_pct  = float(row["predicted_prob"]) * 100
        badge_cls = "badge-risk-high" if is_sif else "badge-risk-medium"

        st.markdown(
            f"""
            <div class="report-card">
                <div class="report-card-header">
                    <span class="report-id">Case #{row['example_id']} &bull; ID: {row['incident_id']} &bull; {row['year']} &bull; {row['incident_type']}</span>
                    <div>
                        <span class="badge {badge_cls}">{row['case_type']}</span>
                        <span class="badge badge-model">Risk Score: {risk_pct:.1f}%</span>
                    </div>
                </div>
                <div style="font-size:0.8rem;color:#94A3B8;margin-bottom:6px;">
                    <b>Official OSHA Event:</b> {row['event_title']} &bull; <b>Outcome:</b> {row['true_outcome']}
                </div>
                <div class="report-narrative">
                    {row['narrative_highlighted_html']}
                </div>
                <div class="why-flagged-box">
                    <span>💡</span>
                    <div><b>Why Flagged:</b> {row['why_flagged']}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# PAGE 6 — LIVE PREDICTOR
# ===========================================================================
elif page == "Live Predictor":
    render_header("Live Predictor", active_model_choice)

    st.markdown("### ⚡ Live Narrative Precursor Risk Analyzer")
    st.write(
        "Paste an unstructured incident narrative or near-miss report below for instant SIF precursor screening."
    )

    # Pre-filled example scenarios
    preset_dict = {
        "Custom Narrative": "",
        "Example 1: Machine Entrapment (High Risk Precursor)":
            "An employee was clearing a jam in the mechanical conveyor belt roller when his hand was caught in the rotating pulley mechanism.",
        "Example 2: Elevated Fall Hazard (High Risk Precursor)":
            "A construction laborer was working on an unguarded scaffold approximately 20 feet above the ground when he slipped and fell onto the concrete slab below.",
        "Example 3: Chemical Splash / Eye Hazard (High Risk Precursor)":
            "A maintenance technician was replacing an acid line valve when high pressure caustic solution sprayed onto his face and eyes.",
        "Example 4: Ergonomic Strain (Low Risk Precursor)":
            "An office worker felt a sharp pain in their lower back while lifting a cardboard box of printer paper from the supply shelf.",
    }

    selected_preset  = st.selectbox("Or choose a pre-filled incident scenario:", list(preset_dict.keys()), index=1)
    default_text     = preset_dict[selected_preset] if selected_preset != "Custom Narrative" else ""

    user_narrative = st.text_area(
        "Incident Narrative",
        value=default_text,
        height=130,
        placeholder="Describe the incident sequence, equipment involved, and kinetic energy hazards...",
    )

    if st.button("🚀 Analyze Precursor Risk", type="primary") and user_narrative.strip():
        # Mask outcome-leakage words for fair prediction
        LEAK_REGEX = re.compile(
            r"amputat\w*|sever(ed|ing|ance)\b|enucleat\w*|avuls\w*|"
            r"lost (his|her|the|their|an?) \w*\s?(eye|vision|sight)\w*|"
            r"loss of (an |the )?(eye|vision|sight)|fractur\w*|broke\w*|skull|"
            r"intracranial|hemorrhag\w*|brain|concuss\w*|spinal cord|paraly\w*|"
            r"electrocut\w*|asphyxia\w*|died|death|fatal\w*|deceased|"
            r"3rd degree|third degree|crush\w*",
            re.IGNORECASE,
        )
        masked_input  = LEAK_REGEX.sub(" ", user_narrative)

        exp           = explainer.explain_text(masked_input, top_words=6)
        prob          = exp["predicted_prob"]
        rec_threshold = metrics["high_recall_tuning"]["selected_threshold_val"]
        is_flagged    = prob >= rec_threshold

        st.markdown("<br>", unsafe_allow_html=True)
        res_col1, res_col2 = st.columns([1, 1.5])

        with res_col1:
            st.markdown(
                """
                <div class="kpi-card" style="text-align:center;">
                    <div class="kpi-title">Precursor Risk Score</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            # Render gauge as a native Streamlit Plotly chart (not via HTML embed)
            st.plotly_chart(render_gauge(prob, rec_threshold), use_container_width=True)

        with res_col2:
            badge_class = (
                "badge-risk-high"   if prob >= 0.5
                else ("badge-risk-medium" if is_flagged else "badge-risk-low")
            )
            status_text = (
                "HIGH RISK SIF PRECURSOR"   if prob >= 0.5
                else ("POTENTIAL SIF PRECURSOR" if is_flagged else "LOW RISK / OTHER SEVERE INJURY")
            )
            rec_action = (
                "🚨 **Immediate Priority Review Required**: Incident narrative contains "
                "high-hazard kinetic/mechanical precursors with life-altering potential."
                if is_flagged else
                "✅ **Standard Processing**: Routine safety logging; no critical SIF precursors detected."
            )

            highlighted_html = explainer.highlight_narrative_html(user_narrative, exp["trigger_words"])

            st.markdown(
                f"""
                <div class="kpi-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
                        <span class="kpi-title" style="margin:0;">Model Recommendation</span>
                        <span class="badge {badge_class}">{status_text}</span>
                    </div>
                    <div style="font-size:0.95rem;color:#E2E8F0;margin-bottom:14px;">{rec_action}</div>
                    <div class="kpi-title">Highlighted Hazard Triggers</div>
                    <div style="background:rgba(15,23,42,0.6);padding:10px 14px;border-radius:8px;
                                line-height:1.6;border:1px solid #1E293B;">
                        {highlighted_html}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Word-level contributions table
        st.markdown("#### 🔍 Word-Level Feature Contributions")
        pos_contribs = exp["top_positive_contributions"]
        if pos_contribs:
            contrib_df = pd.DataFrame(pos_contribs)[["term", "tfidf", "weight", "contribution"]]
            contrib_df.columns = ["Precursor Term", "TF-IDF Weight", "Model Coefficient", "Total Impact"]
            st.dataframe(contrib_df, use_container_width=True)


# ===========================================================================
# PAGE 7 — ABOUT & METHODOLOGY
# ===========================================================================
elif page == "About & Methodology":
    render_header("About & Methodology", active_model_choice)

    st.markdown("### 📚 Methodology, Ethics & System Specifications")
    st.markdown(
        r"""
        #### 1. What is a SIF Precursor?
        In occupational safety (Campbell Institute / OSHA framework), serious injuries and fatalities (SIFs)
        follow different causal mechanisms than minor first-aid incidents. Minor incidents often stem from
        behavior or slips, whereas SIFs involve high-energy sources:
        - **Gravity:** Falls from heights > 6 feet, scaffolding, roof edges.
        - **Mechanical / Kinetic:** Unguarded machinery, conveyors, rotating blades, press rollers.
        - **Electrical:** Arc flash, high voltage contact.
        - **Vehicular:** Forklifts, heavy haulers, traffic zones.
        - **Trench / Structural:** Cave-ins, collapsing excavations.

        #### 2. Labeling Methodology
        The ground truth label is derived **strictly from structured hospital reports**:
        - `label = 1`: Amputation, Loss of Eye, or Life-Threatening intracranial / internal organ trauma.
        - `label = 0`: Other severe injuries (e.g. sprains, non-life-threatening lacerations).

        **Zero narrative text was used in building the labels.**

        #### 3. Why High Recall Matters
        In a standard ML system, optimizing accuracy with a 0.50 cutoff produces balanced precision and recall.
        However, in safety monitoring:

        $$\text{Cost}(\text{False Negative}) \gg \text{Cost}(\text{False Positive})$$

        Missing a SIF precursor means an uncontrolled fatal risk remains unmitigated on the job site.
        By operating at **threshold = 0.248**, the system captures **95.14% of all SIF precursors**,
        triaging 52.3% of incoming reports.

        #### 4. Ethics & Human-in-the-Loop AI
        > ⚠️ **Important:** This machine learning tool is an automated triage decision support system.
        > It is designed to **assist and accelerate** safety professionals during manual audits,
        > not replace professional judgment. Final hazard abatement and site inspection decisions
        > must always be confirmed by qualified safety engineers.
        """
    )
