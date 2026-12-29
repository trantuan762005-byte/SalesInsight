from __future__ import annotations

import pandas as pd
import streamlit as st

from src.services.business_insights_service import generate_business_insights
from src.ui.components import empty_state, page_header, render_page_feedback, section_heading
from src.ui.forecasting_components import (
    FORECAST_RESULT_KEY,
    FORECAST_RESULT_SOURCE_KEY,
    render_forecast_source_selector,
    result_matches_current_source,
)


def _money(value) -> str:
    return "N/A" if value is None or pd.isna(value) else f"{float(value):,.2f}"


def _render_insight(item: dict) -> None:
    with st.container(border=True):
        st.caption(item["category"])
        st.subheader(item["title"])
        st.markdown("**Evidence**")
        for evidence in item["evidence"]:
            st.markdown(f"- {evidence}")
        st.markdown(f"**Interpretation:** {item['interpretation']}")
        st.markdown(f"**Suggested action:** {item['recommended_action']}")
        with st.expander("How this insight was generated"):
            st.caption(item["rule"])


def render() -> None:
    page_header(
        "INSIGHTS / RECOMMENDATIONS",
        "Business insights",
        "Evidence-backed observations from the selected successful ETL Processing ID. Every insight includes evidence, interpretation, a suggested action and its calculation rule.",
    )
    render_page_feedback("business_insights")
    selection = render_forecast_source_selector()
    if selection is None:
        return
    _, loaded, dataset_id, processing_id = selection

    source_start = loaded.frame["InvoiceDate"].min()
    source_end = loaded.frame["InvoiceDate"].max()
    st.caption(
        f"Dataset: {loaded.dataset.get('name', dataset_id)} · "
        f"Processing ID: {processing_id} · "
        f"Date coverage: {source_start.date()} → {source_end.date()}"
    )
    for warning in loaded.warnings:
        st.warning(warning)

    cached_forecast = st.session_state.get(FORECAST_RESULT_KEY)
    cached_source = st.session_state.get(FORECAST_RESULT_SOURCE_KEY)
    forecast_matches = result_matches_current_source(cached_source)
    result = generate_business_insights(
        loaded.frame,
        forecast_result=cached_forecast,
        forecast_source_matches=forecast_matches,
    )

    summary = result["summary"]
    section_heading(
        "Executive snapshot",
        "All measures use the exact selected Dataset and Processing ID.",
    )
    metrics = [
        ("Gross Revenue", _money(summary["gross_revenue"])),
        ("Confirmed Return Value", _money(summary["return_value"])),
        ("Net Revenue", _money(summary["net_revenue"])),
        ("Valid sale orders", f"{summary['total_orders']:,}"),
        ("Valid customers", f"{summary['total_customers']:,}"),
        ("Average Order Value", _money(summary["average_order_value"])),
    ]
    columns = st.columns(3)
    for index, (label, value) in enumerate(metrics):
        columns[index % 3].metric(label, value)

    st.caption(
        f"Insight period: {result['selected_start']} → {result['selected_end']}. "
        "Revenue growth is shown only when source coverage spans both full comparison months."
    )
    section_heading(
        "Evidence-backed findings",
        f"{len(result['insights']):,} observations generated from the selected data.",
    )
    if not result["insights"]:
        empty_state(
            "No supported insight for this data",
            "The selected Processing ID does not contain enough valid data or dimensions for the current insight rules. No estimates are invented.",
            "✧",
        )
    else:
        for item in result["insights"]:
            _render_insight(item)

        export = pd.DataFrame([
            {
                "Category": item["category"],
                "Title": item["title"],
                "Evidence": " | ".join(item["evidence"]),
                "Interpretation": item["interpretation"],
                "SuggestedAction": item["recommended_action"],
                "Rule": item["rule"],
                "DatasetID": dataset_id,
                "ProcessingID": processing_id,
            }
            for item in result["insights"]
        ])
        st.download_button(
            "Download business insights CSV",
            data=export.to_csv(index=False, lineterminator="\n").encode("utf-8-sig"),
            file_name=f"salesinsight_business_insights_{processing_id[:12]}.csv",
            mime="text/csv",
            key="download_business_insights_csv",
            type="primary",
        )

    if cached_forecast and not forecast_matches:
        st.caption(
            "A forecasting experiment exists in this session but belongs to another Dataset or Processing ID. "
            "It is intentionally excluded from these insights."
        )
