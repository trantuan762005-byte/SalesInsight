from __future__ import annotations
import streamlit as st
from src.ui.components import page_header, section_heading, empty_state, dataset_required

def render() -> None:
    page_header("ANALYSIS / SALES","Sales analytics","Explore revenue performance across time, products, categories, customers, and regions where those fields are available.")
    if not st.session_state.get("active_dataset_id"): dataset_required()
    with st.container(border=True):
        st.markdown("<div class='filter-bar-title'>ANALYSIS FILTERS</div>",unsafe_allow_html=True)
        c1,c2,c3,c4=st.columns(4)
        with c1: st.selectbox("Date range",["All available dates"],disabled=True,key="analytics_date_range")
        with c2: st.selectbox("Category",["All categories"],disabled=True,key="analytics_category")
        with c3: st.selectbox("Product",["All products"],disabled=True,key="analytics_product")
        with c4: st.selectbox("Region",["All regions"],disabled=True,key="analytics_region")
        st.caption("Filters will be enabled when dataset loading and query services are available.")
    section_heading("Revenue analysis","Compare sales performance across selected periods.")
    c1,c2=st.columns([1.55,1],gap="medium")
    with c1: empty_state("Revenue by time","Monthly, quarterly, and yearly revenue charts will use the active dataset.","⌁",True)
    with c2: empty_state("Revenue by category","Category contribution requires category fields in the source data.","◔",True)
    c1,c2=st.columns(2,gap="medium")
    with c1:
        section_heading("Product performance")
        empty_state("Product analysis pending","Top products and product-level trends will appear here.","▥",True)
    with c2:
        section_heading("Customer & regional analysis")
        empty_state("Optional dimensions","These analyses require customer or region columns in the source file.","◎",True)
