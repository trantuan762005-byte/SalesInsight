from __future__ import annotations

import streamlit as st

from src.ui.components import dataset_required, empty_state, page_header, render_page_feedback, render_shared_filters, section_heading


def render() -> None:
    page_header("ANALYSIS / SALES", "Sales analytics", "Explore revenue performance across time, products, categories, customers, and regions where those fields are available.")
    render_page_feedback("sales_analytics")
    render_shared_filters()
    if not st.session_state.get("active_dataset_id"):
        dataset_required()

    section_heading("Revenue analysis", "Compare sales performance across selected periods.")
    left, right = st.columns([1.55, 1], gap="medium")
    with left:
        empty_state("Revenue by time", "Monthly, quarterly, and yearly revenue charts will use the active dataset.", "⌁", True)
    with right:
        empty_state("Revenue by category", "Category contribution requires category fields in the source data.", "◔", True)

    left, right = st.columns(2, gap="medium")
    with left:
        section_heading("Product performance")
        empty_state("Product analysis pending", "Top products and product-level trends will appear after data preparation.", "▥", True)
    with right:
        section_heading("Customer & regional analysis")
        empty_state("Optional dimensions", "Customer and regional analysis require the corresponding source columns.", "◎", True)
