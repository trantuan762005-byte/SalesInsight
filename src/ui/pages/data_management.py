from __future__ import annotations

import streamlit as st

from src.ui.components import empty_state, feature_card, page_header, render_page_feedback, section_heading


def render() -> None:
    page_header("WORKSPACE / DATA", "Data management", "Import retail sales files, inspect their structure, validate data quality, and prepare a clean dataset for analysis.")
    render_page_feedback("data_management")
    section_heading("Import a dataset", "CSV and Excel ingestion will be implemented in the data-processing phase.")
    st.markdown(
        """
        <div class="upload-panel">
          <div class="upload-icon">⇧</div>
          <div class="upload-title">Bring your sales data into SalesInsight</div>
          <div class="upload-copy">CSV and Excel import · Column mapping · Data quality review</div>
          <div class="upload-note">Upload controls are intentionally not active in this UI-only phase.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<div class='spacer-md'></div>", unsafe_allow_html=True)
    section_heading("Dataset workspace", "Imported datasets will be listed here and can be selected from the sidebar.")
    datasets = st.session_state.get("datasets", [])
    if datasets:
        st.dataframe(
            [{"Dataset": item.get("name", "Unnamed dataset"), "Rows": item.get("row_count", "—"), "Status": item.get("status", "Session only")} for item in datasets if isinstance(item, dict)],
            use_container_width=True,
            hide_index=True,
        )
    else:
        empty_state("No datasets imported", "After data ingestion is implemented, imported datasets and their row counts, date ranges, and preparation status will be listed here.", "▤", True)

    st.markdown("<div class='spacer-md'></div>", unsafe_allow_html=True)
    section_heading("Data preparation workflow", "The system will guide users through each step before data is stored.")
    cols = st.columns(4, gap="small")
    workflow = [
        ("01", "Upload", "Read CSV or Excel source files."),
        ("02", "Map columns", "Match source fields to standard fields."),
        ("03", "Validate", "Identify missing, duplicate, and invalid values."),
        ("04", "Prepare", "Clean, transform, and save the dataset."),
    ]
    for col, (number, title, copy) in zip(cols, workflow):
        with col:
            st.markdown(
                f"<div class='workflow-card'><div class='workflow-number'>{number}</div><div class='workflow-title'>{title}</div><div class='workflow-copy'>{copy}</div></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div class='spacer-md'></div>", unsafe_allow_html=True)
    section_heading("Data quality checks", "Issues will be shown with severity and an explicit resolution path.")
    checks = st.columns(3, gap="medium")
    items = [
        ("◷", "Date validation", "Parse dates, identify invalid timestamps, and detect gaps in the time series.", "Planned · Phase 3"),
        ("∅", "Missing values", "Measure missingness in required and optional fields.", "Planned · Phase 3"),
        ("≋", "Duplicates & anomalies", "Flag duplicates, negative values, and unusual amounts for review.", "Planned · Phase 3"),
    ]
    for col, item in zip(checks, items):
        with col:
            feature_card(*item)
