from __future__ import annotations

import streamlit as st

from src.ui.components import dataset_required, empty_state, feature_card, page_header, render_page_feedback, render_shared_filters, section_heading

MODELS = [
    "Naive Forecast", "Seasonal Naive", "Moving Average",
    "Simple Exponential Smoothing", "Holt's Linear Trend",
    "Holt-Winters", "ARIMA", "SARIMA",
]


def render() -> None:
    page_header("ANALYSIS / PREDICTIVE", "Revenue forecasting", "Forecast monthly retail revenue, compare time-series approaches, and review the assumptions behind each experiment.")
    render_page_feedback("forecasting")
    render_shared_filters()
    if not st.session_state.get("active_dataset_id"):
        dataset_required()

    with st.container(border=True):
        section_heading("Forecast configuration", "Configuration controls are designed now; model execution is outside Phase 2.")
        c1, c2, c3 = st.columns([1.3, 1, 1])
        with c1:
            st.selectbox("Forecasting model", MODELS, disabled=True, key="forecast_model")
        with c2:
            st.selectbox("Forecast horizon", ["3 months"], disabled=True, key="forecast_horizon")
        with c3:
            st.selectbox("Target metric", ["Monthly net revenue"], disabled=True, key="forecast_target")
        st.button("Run forecast", disabled=True, type="primary", key="forecast_run_disabled")
        st.caption("Model execution will be enabled after the forecasting engine is implemented.")

    st.markdown("<div class='spacer-md'></div>", unsafe_allow_html=True)
    section_heading("Forecast visualization", "Actual revenue and predicted values will share a consistent monthly scale.")
    empty_state("No forecast available", "Prepare a monthly revenue series, then run a forecasting experiment to display actuals, predictions, and supported prediction intervals.", "⌁")

    section_heading("Forecasting methods", "Model availability will depend on the length and structure of the selected time series.")
    cols = st.columns(3, gap="medium")
    models = [
        ("01", "Baseline methods", "Naive and seasonal naive forecasts provide transparent reference points.", "Planned model group"),
        ("02", "Smoothing methods", "Moving average, SES, Holt, and Holt-Winters methods.", "Planned model group"),
        ("03", "ARIMA family", "ARIMA and SARIMA when history length and seasonality are suitable.", "Planned model group"),
    ]
    for col, item in zip(cols, models):
        with col:
            feature_card(*item)
