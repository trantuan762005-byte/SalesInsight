from __future__ import annotations

import streamlit as st
from dotenv import load_dotenv

from config import PAGE_CONFIG
from src.ui.storage_bootstrap import initialize_storage
from src.ui.components import render_error_state
from src.ui.navigation import render_sidebar
from src.ui.state import initialize_session_state, set_page_error
from src.ui.theme import apply_theme
from src.ui.pages import (
    overview,
    data_management,
    sales_analytics,
    forecasting,
    model_evaluation,
    business_insights,
    reports,
)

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
    load_dotenv()
    initialize_session_state(st.session_state)
    apply_theme()

    initialize_storage()
    if st.session_state.get("storage_error"):
        st.error(f"Storage is not available: {st.session_state.storage_error}")

    selected_page = render_sidebar()
    renderer = PAGES.get(selected_page, overview.render)
    try:
        renderer()
    except Exception as exc:
        set_page_error(st.session_state, selected_page, str(exc))
        render_error_state(
            "This page could not be rendered",
            "The application shell is still available. Review the technical details and retry the page.",
            repr(exc),
        )

    st.markdown(
        "<div class='app-footer'>SalesInsight · Retail Sales Analytics & Forecasting Platform</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
