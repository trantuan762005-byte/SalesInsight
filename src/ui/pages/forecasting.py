from __future__ import annotations
import streamlit as st
from src.ui.components import page_header, section_heading, empty_state, dataset_required, feature_card

def render() -> None:
    page_header("ANALYSIS / PREDICTIVE","Revenue forecasting","Forecast monthly retail revenue, compare forecasting approaches, and review the assumptions behind each experiment.")
    if not st.session_state.get("active_dataset_id"): dataset_required()
    section_heading("Forecast configuration","Forecasting controls will be connected after the time-series pipeline is implemented.")
    c1,c2,c3=st.columns(3)
    with c1: st.selectbox("Forecast horizon",["3 months"],disabled=True)
    with c2: st.selectbox("Target metric",["Net revenue"],disabled=True)
    with c3: st.selectbox("Frequency",["Monthly"],disabled=True)
    empty_state("No forecast available","Prepare a monthly revenue series and run a forecasting experiment to view actual versus predicted revenue.","↗")
    section_heading("Planned forecasting models")
    cols=st.columns(3)
    models=[("01","Naive & seasonal naive","Baseline methods for model comparison."),("02","Moving average & smoothing","Moving Average, SES, Holt, and Holt-Winters."),("03","ARIMA family","ARIMA and SARIMA when data length and seasonality are suitable.")]
    for col,item in zip(cols,models):
        with col: feature_card(*item,status="Forecasting engine")
