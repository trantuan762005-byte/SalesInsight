from __future__ import annotations
import streamlit as st
from src.ui.components import page_header, section_heading, empty_state, feature_card, dataset_required

def render() -> None:
    page_header("INSIGHTS / RECOMMENDATIONS","Business insights","Translate measured sales patterns and evaluated forecasts into transparent findings and practical review prompts.")
    if not st.session_state.get("active_dataset_id"): dataset_required()
    section_heading("Evidence-backed findings","Insights will be generated only when supporting calculations are available.")
    empty_state("No insights generated","Import a dataset and complete sales analysis to discover measurable changes, patterns, and potential risks.","✧")
    section_heading("Insight categories")
    cols=st.columns(3)
    items=[("↗","Revenue movements","Growth, decline, and unusual monthly changes."),("▥","Product performance","Products and categories contributing to revenue."),("!","Forecast alerts","Potential future declines based on evaluated forecasts.")]
    for col,item in zip(cols,items):
        with col: feature_card(*item,status="Rule-based insights")
