from __future__ import annotations
import streamlit as st
from config import PAGE_CONFIG
from src.ui.navigation import render_sidebar
from src.ui.theme import apply_theme
from src.ui.pages import overview, data_management, sales_analytics, forecasting, model_evaluation, business_insights, reports

PAGES = {
    "overview": overview.render,
    "data_management": data_management.render,
    "sales_analytics": sales_analytics.render,
    "forecasting": forecasting.render,
    "model_evaluation": model_evaluation.render,
    "business_insights": business_insights.render,
    "reports": reports.render,
}

def main() -> None:
    st.set_page_config(**PAGE_CONFIG)
    apply_theme()
    st.session_state.setdefault("active_dataset_id", None)
    st.session_state.setdefault("datasets", [])
    selected_page = render_sidebar()
    PAGES.get(selected_page, overview.render)()
    st.markdown("<div class='app-footer'>SalesInsight · Retail Sales Analytics & Forecasting Platform</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()
