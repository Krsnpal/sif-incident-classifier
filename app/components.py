"""
Reusable UI components and interactive charts for the SIF Precursor Detector Dashboard.
All Plotly figures use a strict two-step theming approach:
  1. fig.update_layout(non-axis kwargs only)
  2. apply_dark_theme(fig)  <-- always last, handles all axis styling separately
This avoids the Plotly 7.x TypeError for duplicate xaxis/yaxis kwargs.
"""
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Dark theme base dict — MUST NOT contain 'xaxis' or 'yaxis' keys
# ---------------------------------------------------------------------------
PLOTLY_DARK_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#94A3B8", family="Inter, sans-serif"),
    margin=dict(l=40, r=40, t=50, b=40),
    legend=dict(
        bgcolor="rgba(17, 26, 46, 0.8)",
        bordercolor="#1E293B",
        borderwidth=1,
        font=dict(color="#CBD5E1"),
    ),
)

_AXIS_STYLE = dict(
    gridcolor="#1E293B",
    zerolinecolor="#334155",
    tickfont=dict(color="#94A3B8"),
)


def apply_dark_theme(fig: go.Figure) -> go.Figure:
    """Apply consistent dark styling to a Plotly figure safely.

    Always call this LAST after all update_layout / update_xaxes / update_yaxes
    calls so its axis styles are not overridden.
    """
    fig.update_layout(**PLOTLY_DARK_LAYOUT)
    fig.update_xaxes(**_AXIS_STYLE)
    fig.update_yaxes(**_AXIS_STYLE)
    return fig


# ---------------------------------------------------------------------------
# Header / KPI helpers
# ---------------------------------------------------------------------------

def render_header(active_page: str = "Overview", active_model: str = "TF-IDF + Logistic Regression"):
    """Render the top dashboard navigation bar with badges."""
    st.markdown(
        f"""
        <div class="header-container">
            <div class="header-title-box">
                <h1>SIF Precursor Detector</h1>
                <p>OSHA Severe Injury Narrative Classifier &bull; Tuned for High-Recall Safety Triage</p>
            </div>
            <div class="header-badges">
                <span class="badge badge-osha">OSHA 2015-2025</span>
                <span class="badge badge-model">{active_model}</span>
                <span class="badge badge-risk-high">Target Recall: &ge;95%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(title: str, value: str, subtitle: str = "", delta_color: str = "#F8FAFC"):
    """Render a KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value" style="color: {delta_color};">{value}</div>
            <div class="kpi-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Chart: Confusion Matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm: list, threshold: float = 0.5):
    """Plot an interactive confusion matrix heatmap."""
    labels = ["Non-SIF (0)", "SIF Precursor (1)"]
    z = np.array(cm)
    total = np.sum(z)

    annotations = []
    names = [
        ["TN (True Negative)", "FP (False Alarm)"],
        ["FN (Dangerous Miss)", "TP (SIF Caught)"],
    ]
    for i in range(2):
        for j in range(2):
            val = z[i][j]
            pct = (val / total) * 100
            annotations.append(
                dict(
                    x=labels[j],
                    y=labels[i],
                    text=f"<b>{val:,}</b><br><span style='font-size:11px;'>{pct:.1f}%</span><br>"
                         f"<span style='font-size:10px; color:#CBD5E1;'>{names[i][j]}</span>",
                    showarrow=False,
                    font=dict(color="#F8FAFC", size=13),
                )
            )

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale=[[0, "#0F172A"], [0.5, "#1E3A8A"], [1, "#3B82F6"]],
            showscale=False,
            hoverongaps=False,
        )
    )
    fig.update_layout(
        title=f"Confusion Matrix (Threshold = {threshold:.3f})",
        annotations=annotations,
        height=340,
    )
    fig.update_xaxes(title_text="Predicted Class")
    fig.update_yaxes(title_text="True Ground Truth")
    apply_dark_theme(fig)
    return fig


# ---------------------------------------------------------------------------
# Chart: Precision-Recall Curves
# ---------------------------------------------------------------------------

def plot_pr_curves(plots_data: dict, current_point: dict = None):
    """Plot interactive Precision-Recall curves comparing Models & Leakage."""
    fig = go.Figure()

    # Masked LogReg
    lr = plots_data["pr_curve"]["logreg"]
    fig.add_trace(
        go.Scatter(
            x=lr["recall"],
            y=lr["precision"],
            mode="lines",
            name=f"TF-IDF + LogReg (PR-AUC: {lr['prauc']:.3f})",
            line=dict(color="#3B82F6", width=2.5),
        )
    )

    # Masked SVM
    svm = plots_data["pr_curve"]["svm"]
    fig.add_trace(
        go.Scatter(
            x=svm["recall"],
            y=svm["precision"],
            mode="lines",
            name=f"Calibrated SVM (PR-AUC: {svm['prauc']:.3f})",
            line=dict(color="#10B981", width=2, dash="dot"),
        )
    )

    # Leaky model
    leaky = plots_data["pr_curve"]["leaky"]
    fig.add_trace(
        go.Scatter(
            x=leaky["recall"],
            y=leaky["precision"],
            mode="lines",
            name=f"Leaky Model (PR-AUC: {leaky['prauc']:.3f})",
            line=dict(color="#F59E0B", width=1.5, dash="dash"),
        )
    )

    # Current operating point marker
    if current_point:
        fig.add_trace(
            go.Scatter(
                x=[current_point["recall"]],
                y=[current_point["precision"]],
                mode="markers",
                name=f"Selected Threshold ({current_point['threshold']:.2f})",
                marker=dict(size=12, color="#EF4444", symbol="star"),
            )
        )

    # Target recall line
    fig.add_vline(x=0.95, line_width=1.5, line_dash="dash", line_color="#EF4444")
    fig.add_annotation(
        x=0.95, y=0.3,
        text="Target Recall (95%)",
        showarrow=True, arrowhead=1,
        font=dict(color="#EF4444", size=11),
    )

    fig.update_layout(title="Precision-Recall Curve (Test Split)", height=380)
    fig.update_xaxes(title_text="Recall (Safety Coverage)", range=[0, 1.02])
    fig.update_yaxes(title_text="Precision", range=[0, 1.05])
    apply_dark_theme(fig)
    return fig


# ---------------------------------------------------------------------------
# Chart: ROC Curves
# ---------------------------------------------------------------------------

def plot_roc_curves(plots_data: dict, current_fpr: float = None, current_tpr: float = None):
    """Plot interactive ROC curves comparing Models & Leakage."""
    fig = go.Figure()

    # LogReg
    lr = plots_data["roc_curve"]["logreg"]
    fig.add_trace(
        go.Scatter(
            x=lr["fpr"], y=lr["tpr"], mode="lines",
            name=f"TF-IDF + LogReg (ROC-AUC: {lr['auc']:.3f})",
            line=dict(color="#3B82F6", width=2.5),
        )
    )

    # SVM
    svm = plots_data["roc_curve"]["svm"]
    fig.add_trace(
        go.Scatter(
            x=svm["fpr"], y=svm["tpr"], mode="lines",
            name=f"Calibrated SVM (ROC-AUC: {svm['auc']:.3f})",
            line=dict(color="#10B981", width=2, dash="dot"),
        )
    )

    # Leaky
    leaky = plots_data["roc_curve"]["leaky"]
    fig.add_trace(
        go.Scatter(
            x=leaky["fpr"], y=leaky["tpr"], mode="lines",
            name=f"Leaky Model (ROC-AUC: {leaky['auc']:.3f})",
            line=dict(color="#F59E0B", width=1.5, dash="dash"),
        )
    )

    # Diagonal reference
    fig.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Random Chance",
            line=dict(color="#64748B", width=1, dash="dash"),
        )
    )

    if current_fpr is not None and current_tpr is not None:
        fig.add_trace(
            go.Scatter(
                x=[current_fpr], y=[current_tpr], mode="markers",
                name="Selected Operating Point",
                marker=dict(size=12, color="#EF4444", symbol="star"),
            )
        )

    fig.update_layout(title="Receiver Operating Characteristic (ROC)", height=380)
    fig.update_xaxes(title_text="False Positive Rate (1 - Specificity)", range=[0, 1.02])
    fig.update_yaxes(title_text="True Positive Rate (Recall)", range=[0, 1.02])
    apply_dark_theme(fig)
    return fig


# ---------------------------------------------------------------------------
# Chart: Threshold / Workload Tradeoff
# ---------------------------------------------------------------------------

def plot_threshold_workload_tradeoff(thresh_df: pd.DataFrame, chosen_thresh: float):
    """Plot threshold vs Recall vs Workload trade-off curve."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=thresh_df["threshold"],
            y=thresh_df["recall"] * 100,
            mode="lines",
            name="Recall (% SIF Caught)",
            line=dict(color="#EF4444", width=2.5),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=thresh_df["threshold"],
            y=thresh_df["precision"] * 100,
            mode="lines",
            name="Precision (% Valid Alerts)",
            line=dict(color="#3B82F6", width=2),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=thresh_df["threshold"],
            y=thresh_df["workload_pct"],
            mode="lines",
            name="Workload (% Sent for Review)",
            line=dict(color="#F59E0B", width=2, dash="dot"),
        )
    )

    fig.add_vline(x=chosen_thresh, line_width=2, line_dash="solid", line_color="#10B981")
    fig.add_annotation(
        x=chosen_thresh, y=95,
        text=f"Selected: {chosen_thresh:.3f}",
        showarrow=True, arrowhead=1,
        font=dict(color="#10B981", size=12, family="Inter, sans-serif"),
    )

    fig.update_layout(
        title="Operating Curves: Recall vs. Workload vs. Precision",
        height=380,
    )
    fig.update_xaxes(title_text="Decision Threshold", range=[0, 1.0])
    fig.update_yaxes(title_text="Percentage (%)", range=[0, 105])
    apply_dark_theme(fig)
    return fig


# ---------------------------------------------------------------------------
# Chart: Risk Gauge
# ---------------------------------------------------------------------------

def render_gauge(risk_score: float, threshold: float = 0.248):
    """Render a Plotly risk score gauge chart."""
    color = (
        "#10B981" if risk_score < threshold
        else ("#F59E0B" if risk_score < 0.6 else "#EF4444")
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score * 100,
            domain={"x": [0, 1], "y": [0, 1]},
            number={"suffix": "%", "font": {"color": color, "size": 36}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B"},
                "bar": {"color": color},
                "bgcolor": "#1E293B",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, threshold * 100], "color": "rgba(16, 185, 129, 0.15)"},
                    {"range": [threshold * 100, 60], "color": "rgba(245, 158, 11, 0.15)"},
                    {"range": [60, 100], "color": "rgba(239, 68, 68, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": "#EF4444", "width": 3},
                    "thickness": 0.75,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC", family="Inter, sans-serif"),
        height=220,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    return fig
