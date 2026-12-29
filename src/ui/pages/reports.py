from __future__ import annotations
import streamlit as st
from src.ui.components import page_header, section_heading, empty_state, feature_card

def render() -> None:
    page_header("INSIGHTS / OUTPUT","Reports & export","Build a shareable summary of sales performance, forecasting results, model evaluation, and data-backed recommendations.")
    section_heading("Report contents","Reports will reflect the selected dataset and analysis configuration.")
    cols=st.columns(3)
    sections=[("01","Executive summary","Key findings and reporting period."),("02","Sales performance","Revenue KPIs, trends, products, and categories."),("03","Forecast results","Forecast horizon, selected model, and estimates."),("04","Model evaluation","MAE, RMSE, WAPE, and validation approach."),("05","Business insights","Evidence-backed findings and suggested actions."),("06","Data appendix","Dataset profile and data-quality summary.")]
    for i,item in enumerate(sections):
        with cols[i%3]: feature_card(*item,status="Report section")
    section_heading("Export center","Export actions will be enabled after report-generation services are implemented.")
    c1,c2,c3=st.columns(3)
    with c1: empty_state("PDF report","Formatted management report with charts and methodology.","▧",True)
    with c2: empty_state("Excel workbook","KPI tables, monthly revenue, and model comparison sheets.","▦",True)
    with c3: empty_state("CSV export","Cleaned transactions and forecast result tables.","⇩",True)
