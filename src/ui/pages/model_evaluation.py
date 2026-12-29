from __future__ import annotations

import streamlit as st

from src.ui.components import dataset_required, empty_state, metric_placeholder, page_header, render_page_feedback, render_shared_filters, section_heading


def render() -> None:
    page_header("ANALYSIS / MODEL EVALUATION", "Model evaluation", "Review out-of-sample forecasting accuracy and compare models using consistent time-aware validation windows.")
    render_page_feedback("model_evaluation")
    render_shared_filters()
    if not st.session_state.get("active_dataset_id"):
        dataset_required()

    cols = st.columns(4, gap="medium")
    metrics = [
        ("BEST MODEL", "Selected after backtesting"),
        ("MAE", "Mean absolute error"),
        ("RMSE", "Root mean squared error"),
        ("WAPE", "Weighted absolute percentage error"),
    ]
    for col, (label, note) in zip(cols, metrics):
        with col:
            metric_placeholder(label, note)

    section_heading("Model comparison", "Metrics must be calculated on identical validation folds for a fair comparison.")
    st.dataframe(
        [],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Model": st.column_config.TextColumn("Model"),
            "MAE": st.column_config.NumberColumn("MAE", format="%.3f"),
            "RMSE": st.column_config.NumberColumn("RMSE", format="%.3f"),
            "WAPE": st.column_config.NumberColumn("WAPE", format="%.2f%%"),
            "MAPE": st.column_config.NumberColumn("MAPE", format="%.2f%%"),
            "Validation folds": st.column_config.NumberColumn("Validation folds", format="%d"),
        },
    )
    left, right = st.columns(2, gap="medium")
    with left:
        section_heading("Error comparison")
        empty_state("No evaluation results", "Error charts will appear after rolling-origin backtesting.", "▥", True)
    with right:
        section_heading("Validation stability")
        empty_state("No fold-level results", "Fold variation will help assess model stability.", "⌁", True)

    section_heading("Evaluation methodology")
    st.markdown(
        """
        <div class="method-note">
          <strong>Time-aware validation</strong>
          <p>SalesInsight will use rolling forecasting origin or expanding-window validation. Random train/test splitting is not used for time-series evaluation.</p>
          <div class="method-tags"><span>MAE</span><span>RMSE</span><span>WAPE</span><span>MAPE when valid</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
