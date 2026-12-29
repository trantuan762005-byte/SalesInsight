from __future__ import annotations

from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st

from src.services.analytics_service import (
    AnalyticsDataError,
    AnalyticsService,
    date_bounds,
    dimension_performance,
    executive_kpis,
    filter_by_date,
    product_performance,
    revenue_contribution,
    revenue_trend,
)
from src.ui.components import empty_state, page_header, render_page_feedback, section_heading


def _money(value) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):,.2f}"


def _go_to_data_management() -> None:
    st.session_state.active_page = "data_management"
    st.rerun()


def _select_data(service: AnalyticsService):
    datasets = service.list_datasets()
    if not datasets:
        empty_state(
            "No dataset available",
            "Upload a source file and complete ETL in Data Management before opening Sales Analytics.",
            "▤",
        )
        st.button("Open Data Management", on_click=_go_to_data_management, type="primary")
        return None

    names = {
        str(item["id"]): str(item.get("name") or item.get("original_filename") or item["id"])
        for item in datasets
    }
    ids = list(names)
    current = st.session_state.get("analytics_dataset_id")
    if current not in ids:
        active = st.session_state.get("active_dataset_id")
        current = str(active) if active is not None and str(active) in ids else ids[0]

    dataset_id = st.selectbox(
        "Dataset",
        ids,
        index=ids.index(current),
        format_func=lambda value: names[value],
        key="analytics_dataset_id",
    )
    st.session_state.active_dataset_id = dataset_id

    runs = service.list_successful_runs(dataset_id)
    if not runs:
        st.warning(
            "Dataset này chưa có ETL run thành công. Hãy quay lại Data Management để kiểm tra chất lượng và chạy ETL."
        )
        st.button("Back to Data Management", on_click=_go_to_data_management, type="primary")
        return None

    by_id = {str(run["processing_id"]): run for run in runs}
    run_ids = list(by_id)
    chosen = st.session_state.get("analytics_processing_id")
    if chosen not in run_ids:
        chosen = run_ids[0]

    def label(processing_id: str) -> str:
        run = by_id[processing_id]
        timestamp = run.get("completed_at") or run.get("started_at") or "Timestamp unavailable"
        return f"{timestamp} · {processing_id[:12]}…"

    processing_id = st.selectbox(
        "Successful ETL Processing ID",
        run_ids,
        index=run_ids.index(chosen),
        format_func=label,
        key="analytics_processing_id",
    )
    return dataset_id, processing_id, by_id[processing_id]


def _kpis(frame: pd.DataFrame, start: date, end: date) -> None:
    values = executive_kpis(frame, start, end)
    cards = [
        ("Gross Revenue", _money(values["gross_revenue"])),
        ("Return Value", _money(values["return_value"])),
        ("Net Revenue", _money(values["net_revenue"])),
        ("Total Orders", f"{values['total_orders']:,}"),
        ("Quantity Sold", f"{values['total_quantity_sold']:,.0f}"),
        ("Customers", "N/A" if values["total_customers"] is None else f"{values['total_customers']:,}"),
        ("Average Order Value", _money(values["average_order_value"])),
        ("Revenue Growth", "—" if values["revenue_growth_rate"] is None else f"{values['revenue_growth_rate']:+.2f}%"),
    ]
    columns = st.columns(4)
    for index, (title, value) in enumerate(cards):
        with columns[index % 4]:
            st.metric(title, value)
    st.caption("Revenue giữ nguyên đơn vị tiền tệ của dữ liệu nguồn; hệ thống không tự quy đổi tiền tệ.")


def _revenue_overview(frame: pd.DataFrame) -> None:
    section_heading("Monthly Revenue Trend", "Gross Revenue, Return Value và Net Revenue theo tháng.")
    monthly = revenue_trend(frame, "Monthly")
    if monthly.empty:
        st.info("Không có dữ liệu ngày hợp lệ để vẽ xu hướng.")
    else:
        long = monthly.melt(
            id_vars="Period",
            value_vars=["GrossRevenue", "ReturnValue", "NetRevenue"],
            var_name="Revenue Type",
            value_name="Revenue",
        )
        fig = px.line(long, x="Period", y="Revenue", color="Revenue Type", markers=True)
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

        left, right = st.columns(2)
        with left:
            section_heading("Sales Quantity Trend")
            fig = px.area(monthly, x="Period", y="QuantitySold")
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=15, b=10))
            st.plotly_chart(fig, use_container_width=True)
        with right:
            section_heading("Revenue Contribution")
            dimension = "Product" if "Product" in frame.columns else "Country"
            contribution = revenue_contribution(frame, dimension, 8)
            contribution = contribution.loc[contribution["NetRevenue"] > 0]
            if contribution.empty:
                st.info("Không đủ dữ liệu dương để tính tỷ trọng.")
            else:
                fig = px.pie(contribution, names=dimension, values="NetRevenue", hole=0.45)
                fig.update_layout(height=280, margin=dict(l=10, r=10, t=15, b=10), legend_title_text="")
                st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        section_heading("Revenue by Product")
        products = product_performance(frame, 10)
        if products.empty:
            st.info("Không có Product hoặc StockCode để phân tích.")
        else:
            dimension = "Product" if "Product" in products.columns else "StockCode"
            fig = px.bar(products.sort_values("NetRevenue"), x="NetRevenue", y=dimension, orientation="h")
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=15, b=10), yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
    with right:
        section_heading("Revenue by Country")
        countries = dimension_performance(frame, "Country", 10)
        if countries.empty:
            st.info("Không có cột Country hoặc không có dữ liệu quốc gia hợp lệ.")
        else:
            fig = px.bar(countries.sort_values("NetRevenue"), x="NetRevenue", y="Country", orientation="h")
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=15, b=10), yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)


def _revenue_analysis(frame: pd.DataFrame) -> None:
    section_heading("Revenue Analysis", "Daily, weekly, monthly, quarterly and yearly revenue.")
    c1, c2 = st.columns(2)
    with c1:
        grain = st.selectbox(
            "Aggregation level", ["Daily", "Weekly", "Monthly", "Quarterly", "Yearly"],
            index=2, key="analytics_grain",
        )
    with c2:
        chart_type = st.selectbox("Chart type", ["Line", "Area", "Bar"], key="analytics_chart_type")

    trend = revenue_trend(frame, grain)
    if trend.empty:
        st.info("Không có dữ liệu để tổng hợp.")
        return
    long = trend.melt(
        id_vars="Period",
        value_vars=["GrossRevenue", "ReturnValue", "NetRevenue"],
        var_name="Revenue Type",
        value_name="Revenue",
    )
    if chart_type == "Area":
        fig = px.area(long, x="Period", y="Revenue", color="Revenue Type")
    elif chart_type == "Bar":
        fig = px.bar(long, x="Period", y="Revenue", color="Revenue Type", barmode="group")
    else:
        fig = px.line(long, x="Period", y="Revenue", color="Revenue Type", markers=True)
    fig.update_layout(height=370, margin=dict(l=10, r=10, t=20, b=10), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        section_heading("Cumulative Net Revenue")
        cumulative = trend[["Period", "NetRevenue"]].copy()
        cumulative["CumulativeRevenue"] = cumulative["NetRevenue"].cumsum()
        fig = px.area(cumulative, x="Period", y="CumulativeRevenue")
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=15, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        section_heading("Revenue Comparison")
        fig = px.bar(
            trend, x="Period",
            y=["GrossRevenue", "ReturnValue", "NetRevenue"], barmode="group",
        )
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=15, b=10), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    if grain == "Monthly":
        growth = trend.copy()
        growth["MoM Growth (%)"] = growth["NetRevenue"].pct_change() * 100
        growth["YoY Growth (%)"] = growth["NetRevenue"].pct_change(12) * 100
        section_heading("Month-over-Month and Year-over-Year Growth")
        st.dataframe(
            growth[["Period", "GrossRevenue", "ReturnValue", "NetRevenue", "MoM Growth (%)", "YoY Growth (%)"]],
            use_container_width=True,
            hide_index=True,
        )


def _product_analysis(frame: pd.DataFrame) -> None:
    section_heading("Product Analysis", "Xếp hạng sản phẩm theo doanh thu, sản lượng và mức đóng góp.")
    products = product_performance(frame, max(len(frame), 1))
    if products.empty:
        empty_state(
            "Product dimensions unavailable",
            "Processed Data needs Product or StockCode for product-level analysis.",
            "▥",
            compact=True,
        )
        return

    dimension = "Product" if "Product" in products.columns else "StockCode"
    left, right = st.columns(2)
    with left:
        top_n = st.selectbox("Top products", [5, 10, 15, 20], index=1, key="analytics_top_n")
    with right:
        rank_by = st.selectbox(
            "Rank by", ["NetRevenue", "GrossRevenue", "QuantitySold", "Orders"],
            key="analytics_product_rank",
        )
    ranked = products.sort_values(rank_by, ascending=False).head(top_n)
    fig = px.bar(ranked.sort_values(rank_by), x=rank_by, y=dimension, orientation="h")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=15, b=10), yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        ranked[[dimension, "GrossRevenue", "ReturnValue", "NetRevenue", "QuantitySold", "Orders", "RevenueContribution"]],
        use_container_width=True,
        hide_index=True,
    )


def render() -> None:
    page_header(
        "ANALYSIS / SALES",
        "Sales analytics",
        "Understand business performance from an exact successful Phase 3 ETL run. Analytics never reads or modifies Raw Data.",
    )
    render_page_feedback("sales_analytics")
    storage = st.session_state.get("storage_backend")
    if storage is None:
        st.error("Storage chưa sẵn sàng. Hãy kiểm tra cấu hình Local Storage hoặc SQL Server.")
        return

    try:
        service = AnalyticsService(storage)
        selection = _select_data(service)
        if selection is None:
            return
        dataset_id, processing_id, run = selection
        loaded = service.load_processed_data(dataset_id, processing_id)
    except AnalyticsDataError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Không thể tải dữ liệu phân tích: {exc}")
        return

    minimum, maximum = date_bounds(loaded.frame)
    if minimum is None or maximum is None:
        st.warning("Không có ngày hợp lệ để lọc dữ liệu.")
        return
    st.caption(
        f"Dataset: {loaded.dataset.get('name', dataset_id)} · Processing ID: {processing_id} · "
        f"ETL completed: {run.get('completed_at') or run.get('started_at') or 'N/A'}"
    )
    for warning in loaded.warnings:
        st.warning(warning)

    with st.container(border=True):
        st.markdown("**Analysis date range**")
        date_range = st.date_input(
            "Date range",
            value=(minimum, maximum),
            min_value=minimum,
            max_value=maximum,
            key=f"analytics_date_range_{dataset_id}_{processing_id}",
            label_visibility="collapsed",
        )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
    else:
        start, end = minimum, maximum
    if start > end:
        st.error("Ngày bắt đầu phải nhỏ hơn hoặc bằng ngày kết thúc.")
        return

    filtered = filter_by_date(loaded.frame, start, end)
    if filtered.empty:
        st.warning("Không có giao dịch trong khoảng ngày đã chọn.")
        return

    overview, revenue, product = st.tabs(
        ["Executive Overview", "Revenue Analysis", "Product Analysis"]
    )
    with overview:
        section_heading("Executive Sales Overview", "Các chỉ số chính trong khoảng thời gian đã chọn.")
        _kpis(loaded.frame, start, end)
        _revenue_overview(filtered)
    with revenue:
        _revenue_analysis(filtered)
    with product:
        _product_analysis(filtered)
