from __future__ import annotations
import streamlit as st
from src.ui.components import page_header, section_heading, metric_placeholder, empty_state, dataset_required

def render() -> None:
    page_header("WORKSPACE / OVERVIEW","Business overview","Monitor sales performance, understand revenue movements, and keep key business metrics in one place.")
    if not st.session_state.get("active_dataset_id"): dataset_required()
    st.markdown("<div class='spacer-sm'></div>", unsafe_allow_html=True)
    cols=st.columns(4,gap="medium")
    metrics=[("TOTAL REVENUE","Net revenue for the selected period"),("TOTAL ORDERS","Valid sales invoices"),("PRODUCTS SOLD","Total quantity sold"),("AVERAGE ORDER VALUE","Average revenue per order")]
    for col,(label,note) in zip(cols,metrics):
        with col: metric_placeholder(label,note)
    st.markdown("<div class='spacer-md'></div>",unsafe_allow_html=True)
    left,right=st.columns([1.65,1],gap="medium")
    with left:
        section_heading("Revenue performance","Monthly revenue trend for the selected dataset and filters")
        empty_state("Revenue trend will appear here","Connect a dataset to calculate monthly revenue and render the interactive time-series chart.","⌁",True)
    with right:
        section_heading("Revenue composition","Contribution by product category")
        empty_state("No category data yet","Category composition will be available when the uploaded dataset contains category information.","◔",True)
    left,right=st.columns([1.2,1],gap="medium")
    with left:
        section_heading("Top-performing products","Ranked by net revenue")
        empty_state("Product ranking is not available","Product-level insights require a product identifier or product name in the source file.","▥",True)
    with right:
        section_heading("Forecast snapshot","Three-month revenue outlook")
        empty_state("Forecast not generated","Run a forecasting experiment after the sales dataset has been prepared.","↗",True)
