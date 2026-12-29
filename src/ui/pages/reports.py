from __future__ import annotations

import streamlit as st

from src.ui.components import dataset_required, empty_state, feature_card, page_header, render_page_feedback, render_shared_filters, section_heading


def render() -> None:
    page_header("INSIGHTS / OUTPUT", "Reports & export", "Build a shareable summary of sales performance, forecasting results, model evaluation, and data-backed recommendations.")
    render_page_feedback("reports")
    render_shared_filters()
    if not st.session_state.get("active_dataset_id"):
        dataset_required()

    section_heading("Report contents", "Reports will reflect the selected dataset and shared analysis filters.")
    cols = st.columns(3, gap="medium")
    sections = [
        ("01", "Executive summary", "Key findings and reporting period.", "Report section"),
        ("02", "Sales performance", "Revenue KPIs, trends, products, and categories.", "Report section"),
        ("03", "Forecast results", "Forecast horizon, selected model, and estimates.", "Report section"),
        ("04", "Model evaluation", "MAE, RMSE, WAPE, and validation approach.", "Report section"),
        ("05", "Business insights", "Evidence-backed findings and suggested actions.", "Report section"),
        ("06", "Data appendix", "Dataset profile and data-quality summary.", "Report section"),
    ]
    for index, item in enumerate(sections):
        with cols[index % 3]:
            feature_card(*item)

    section_heading("Export center", "Export actions will be enabled after report-generation services are implemented.")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        empty_state("PDF report", "Formatted management report with charts and methodology.", "▧", True)
    with c2:
        empty_state("Excel workbook", "KPI tables, monthly revenue, and model comparison sheets.", "▦", True)
    with c3:
        empty_state("CSV export", "Prepared transactions and forecast result tables.", "⇩", True)
