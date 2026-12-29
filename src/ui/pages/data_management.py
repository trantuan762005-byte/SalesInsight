from __future__ import annotations
import streamlit as st
from src.ui.components import page_header, section_heading, empty_state, feature_card

def render() -> None:
    page_header("WORKSPACE / DATA","Data management","Import retail sales files, inspect their structure, validate data quality, and prepare a clean dataset for analysis.")
    section_heading("Import a dataset","CSV and Excel ingestion will be implemented in Phase 3.")
    st.markdown("<div class='method-note'><strong>Data pipeline</strong><p>Raw file → column mapping → validation → cleaning → transformation → SQL Server.</p><div class='method-tags'><span>CSV</span><span>XLSX</span><span>Data Quality</span><span>ETL</span></div></div>",unsafe_allow_html=True)
    st.markdown("<div class='spacer-md'></div>",unsafe_allow_html=True)
    c1,c2=st.columns(2)
    with c1: empty_state("No file uploaded","The upload and preview workflow will be enabled in the next implementation phase.","⇧")
    with c2: empty_state("No active dataset","After import, choose a dataset to activate analytics and forecasting.","▤")
    section_heading("Data preparation","Planned data-quality checks")
    cols=st.columns(3)
    items=[("01","Schema validation","Required fields, inferred data types, and column mapping."),("02","Quality checks","Missing values, duplicates, invalid dates, and suspicious values."),("03","Business rules","Cancelled invoices, returns, signed quantities, and revenue conventions.")]
    for col,item in zip(cols,items):
        with col: feature_card(*item,status="Phase 3")
