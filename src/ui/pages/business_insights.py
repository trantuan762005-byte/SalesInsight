from __future__ import annotations

import streamlit as st

from src.ui.components import dataset_required, empty_state, feature_card, page_header, render_page_feedback, render_shared_filters, section_heading


def render() -> None:
    page_header("INSIGHTS / RECOMMENDATIONS", "Business insights", "Translate measured sales patterns and evaluated forecasts into transparent findings and practical review prompts.")
    render_page_feedback("business_insights")
    render_shared_filters()
    if not st.session_state.get("active_dataset_id"):
        dataset_required()

    section_heading("Evidence-backed findings", "Every insight will include supporting metrics, a comparison period, and its generation rule.")
    empty_state("No insights generated", "Import a dataset and complete sales analysis to discover measurable changes, patterns, and potential risks.", "✧")

    section_heading("Insight categories")
    cols = st.columns(3, gap="medium")
    items = [
        ("↗", "Revenue movements", "Growth, decline, and unusual monthly changes.", "Rule-based insight"),
        ("▥", "Product performance", "Products and categories contributing to revenue.", "Rule-based insight"),
        ("!", "Forecast alerts", "Potential future declines based on evaluated forecasts.", "Rule-based insight"),
    ]
    for col, item in zip(cols, items):
        with col:
            feature_card(*item)
