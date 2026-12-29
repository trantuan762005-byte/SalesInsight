from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.services.analytics_service import (
    AnalyticsDataError,
    AnalyticsFilters,
    AnalyticsService,
    apply_analytics_filters,
    compare_revenue_period,
    customer_analysis,
    date_bounds,
    dimension_performance,
    executive_kpis,
    export_csv_bytes,
    export_tables,
    geographic_analysis,
    order_analysis,
    product_analysis,
    product_dimension,
    resolve_date_window,
    revenue_trend,
)
from src.ui.components import empty_state, page_header, render_page_feedback, section_heading


_FILTER_KEYS = {
    "product": "analytics_filter_product",
    "category": "analytics_filter_category",
    "country": "analytics_filter_country",
    "customer": "analytics_filter_customer",
    "transaction_type": "analytics_filter_transaction_type",
}


def _money(value: Any) -> str:
    return "—" if value is None or pd.isna(value) else f"{float(value):,.2f}"


def _percent(value: Any) -> str:
    return "N/A" if value is None or pd.isna(value) else f"{float(value):+.2f}%"


def _go_to_data_management() -> None:
    st.session_state.active_page = "data_management"
    st.rerun()


def _reset_analytics_filters() -> None:
    for key in _FILTER_KEYS.values():
        st.session_state[key] = "All"
    date_key = st.session_state.get("analytics_active_date_key")
    if date_key and st.session_state.get("analytics_default_date_range"):
        st.session_state[date_key] = st.session_state["analytics_default_date_range"]
    st.session_state["analytics_period_mode"] = "Selected date range"


def _valid_options(frame: pd.DataFrame, column: str) -> list[str]:
    if column not in frame.columns:
        return []
    values = frame[column].dropna().astype("string").str.strip()
    values = values[~values.str.lower().isin({"", "unknown", "nan", "none", "null", "<na>"})]
    return sorted(values.unique().tolist(), key=str.casefold)


def _select_dataset_and_run(service: AnalyticsService):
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
    active = str(st.session_state.get("active_dataset_id") or "")
    current = st.session_state.get("analytics_dataset_id")
    if current not in ids:
        current = active if active in ids else ids[0]
    dataset_id = st.selectbox(
        "Dataset", ids, index=ids.index(current),
        format_func=lambda value: names[value], key="analytics_dataset_id",
    )
    st.session_state.active_dataset_id = dataset_id

    runs = service.list_successful_runs(dataset_id)
    if not runs:
        st.warning(
            "Dataset chưa có ETL run thành công. Hãy quay lại Data Management để kiểm tra dữ liệu và chạy ETL."
        )
        st.button("Back to Data Management", on_click=_go_to_data_management, type="primary")
        return None
    run_map = {str(run["processing_id"]): run for run in runs}
    run_ids = list(run_map)
    selected = st.session_state.get("analytics_processing_id")
    if selected not in run_ids:
        selected = run_ids[0]

    def _run_label(processing_id: str) -> str:
        run = run_map[processing_id]
        timestamp = run.get("completed_at") or run.get("started_at") or "Timestamp unavailable"
        return f"{timestamp} · {processing_id[:12]}…"

    processing_id = st.selectbox(
        "Successful ETL Processing ID", run_ids, index=run_ids.index(selected),
        format_func=_run_label, key="analytics_processing_id",
    )
    return dataset_id, processing_id, run_map[processing_id]


def _render_filters(frame: pd.DataFrame, dataset_id: str, processing_id: str):
    minimum, maximum = date_bounds(frame)
    if minimum is None or maximum is None:
        st.warning("Không có InvoiceDate hợp lệ để lọc dữ liệu.")
        return None

    date_key = f"analytics_date_range_{dataset_id}_{processing_id}"
    st.session_state["analytics_active_date_key"] = date_key
    defaults = (minimum, maximum)
    st.session_state["analytics_default_date_range"] = defaults
    if date_key not in st.session_state:
        st.session_state[date_key] = defaults

    with st.container(border=True):
        st.markdown("**Shared analytics filters**")
        c1, c2, c3 = st.columns([1.2, 1, 1])
        with c1:
            date_range = st.date_input(
                "Date range", value=st.session_state[date_key],
                min_value=minimum, max_value=maximum,
                key=date_key,
            )
        with c2:
            period_mode = st.selectbox(
                "Date interpretation",
                ["Selected date range", "Full calendar months"],
                key="analytics_period_mode",
                help="Full calendar months expands the selected boundaries to the first and last day of the overlapping months.",
            )
        with c3:
            st.button("Reset filters", key="reset_analytics_filters", on_click=_reset_analytics_filters, use_container_width=True)

        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            start, end = date_range
        elif isinstance(date_range, date):
            start = end = date_range
        else:
            start, end = minimum, maximum
        start = max(start, minimum)
        end = min(end, maximum)
        if start > end:
            st.error("Ngày bắt đầu phải nhỏ hơn hoặc bằng ngày kết thúc.")
            return None
        effective_start, effective_end = resolve_date_window(start, end, period_mode)

        product_column = product_dimension(frame)
        columns = [
            ("Product", product_column),
            ("Category", "Category"),
            ("Country", "Country"),
            ("Customer", "CustomerID"),
            ("Transaction Type", "LineType"),
        ]
        grid = st.columns(5)
        selected_values: dict[str, str] = {}
        for index, (label, column) in enumerate(columns):
            key_name = list(_FILTER_KEYS)[index]
            key = _FILTER_KEYS[key_name]
            options = ["All", *_valid_options(frame, column)]
            if st.session_state.get(key) not in options:
                st.session_state[key] = "All"
            with grid[index]:
                selected_values[key_name] = st.selectbox(
                    label, options, key=key,
                    disabled=column not in frame.columns or len(options) == 1,
                )

    filters = AnalyticsFilters(
        start_date=effective_start,
        end_date=effective_end,
        product=selected_values["product"],
        category=selected_values["category"],
        country=selected_values["country"],
        customer=selected_values["customer"],
        transaction_type=selected_values["transaction_type"],
    )
    return filters, (start, end), (effective_start, effective_end), period_mode


def _metric_cards(values: dict[str, Any]) -> None:
    metrics = [
        ("Gross Revenue", _money(values["gross_revenue"])),
        ("Return Value", _money(values["return_value"])),
        ("Net Revenue", _money(values["net_revenue"])),
        ("Total Orders", f"{values['total_orders']:,}"),
        ("Quantity Sold", f"{values['total_quantity_sold']:,.2f}"),
        ("Customers", "N/A" if values["total_customers"] is None else f"{values['total_customers']:,}"),
        ("Average Order Value", _money(values["average_order_value"])),
        ("Revenue Growth", _percent(values["revenue_growth_rate"])),
    ]
    cols = st.columns(4)
    for index, (label, value) in enumerate(metrics):
        with cols[index % 4]:
            st.metric(label, value)


def _revenue_line_chart(frame: pd.DataFrame, start: date, end: date, title: str = "Monthly Revenue Trend") -> pd.DataFrame:
    trend = revenue_trend(frame, "Monthly", start_date=start, end_date=end)
    section_heading(title, "Gross Revenue, Return Value and Net Revenue use one common date/filter scope.")
    if trend.empty:
        st.info("Không có dữ liệu doanh thu trong phạm vi đã chọn.")
        return trend
    long = trend.melt(
        id_vars=["Period", "PartialPeriod"],
        value_vars=["GrossRevenue", "ReturnValue", "NetRevenue"],
        var_name="Revenue Type", value_name="Revenue",
    )
    fig = px.line(long, x="Period", y="Revenue", color="Revenue Type", markers=True,
                  hover_data={"PartialPeriod": True})
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)
    if trend["PartialPeriod"].any():
        st.caption("Các tháng ở biên có nhãn Partial period vì chỉ bao gồm một phần tháng theo ngày lọc.")
    return trend


def _render_overview(frame: pd.DataFrame, comparison_frame: pd.DataFrame, start: date, end: date) -> None:
    section_heading("Executive Sales Overview", "KPIs and charts share exactly the same effective filters.")
    values = executive_kpis(frame, start, end, comparison_frame=comparison_frame)
    _metric_cards(values)
    st.caption("Sign convention: Gross Revenue ≥ 0; Return Value is a positive deduction; Net Revenue = Gross Revenue − Return Value.")
    st.caption("Average Order Value uses eligible sale invoices. A confirmed return reduces an order only when recorded under the same InvoiceNo; a separate return-only invoice affects Net Revenue but is not counted as a new sale order.")
    audit_flags = ["GrossRevenueInconsistent", "ReturnValueInconsistent", "NetRevenueInconsistent"]
    audit_mask = frame[audit_flags].any(axis=1)
    audit = frame.loc[audit_mask]
    if not audit.empty:
        with st.expander(f"Financial consistency audit: {len(audit):,} inconsistent rows", expanded=True):
            st.warning("Source financial values are retained as evidence but are not authoritative. Gross Revenue and Return Value are derived using the Phase 3 transaction classifications; Net Revenue is always recomputed.")
            evidence_columns = [
                "InvoiceNo", "StoredGrossRevenue", "GrossRevenue", "GrossRevenueDifference",
                "StoredReturnValue", "ReturnValue", "ReturnValueDifference",
                "StoredNetRevenue", "NetRevenue", "NetRevenueDifference",
                "GrossRevenueInconsistent", "ReturnValueInconsistent", "NetRevenueInconsistent",
            ]
            evidence = audit[[column for column in evidence_columns if column in audit.columns]].head(100)
            st.dataframe(evidence, use_container_width=True, hide_index=True)

    trend = _revenue_line_chart(frame, start, end)
    left, right = st.columns(2)
    with left:
        section_heading("Revenue by Product")
        product_result = product_analysis(frame)
        products = product_result["top_net_revenue"]
        dimension = product_result["dimension"]
        if products.empty:
            st.info("Không có Product/StockCode hợp lệ.")
        else:
            chart = px.bar(products.sort_values("NetRevenue"), x="NetRevenue", y=dimension, orientation="h")
            chart.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="")
            st.plotly_chart(chart, use_container_width=True)
    with right:
        section_heading("Revenue by Country")
        countries = geographic_analysis(frame)["top_markets"]
        if countries.empty:
            st.info("Không có cột Country hoặc không có giá trị quốc gia hợp lệ.")
        else:
            chart = px.bar(countries.sort_values("NetRevenue"), x="NetRevenue", y="Country", orientation="h")
            chart.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="")
            st.plotly_chart(chart, use_container_width=True)
    left, right = st.columns(2)
    with left:
        section_heading("Sales Quantity Trend")
        if not trend.empty:
            chart = px.area(trend, x="Period", y="QuantitySold")
            chart.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(chart, use_container_width=True)
    with right:
        section_heading("Revenue Contribution by Product")
        contribution = product_result["all_products"].head(10).copy()
        if contribution.empty:
            st.info("Không có doanh thu sản phẩm để hiển thị tỷ trọng.")
        else:
            chart = px.bar(
                contribution.sort_values("RevenueContribution"),
                x="RevenueContribution", y=dimension, orientation="h",
                labels={"RevenueContribution": "Contribution to filtered dataset revenue (%)"},
            )
            chart.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="")
            st.plotly_chart(chart, use_container_width=True)


def _render_revenue(frame: pd.DataFrame, comparison_frame: pd.DataFrame, start: date, end: date) -> None:
    section_heading("Revenue Analysis", "Choose a time grain and inspect period completeness and growth.")
    c1, c2 = st.columns(2)
    with c1:
        granularity = st.selectbox("Aggregation level", ["Daily", "Weekly", "Monthly", "Quarterly", "Yearly"], index=2)
    with c2:
        chart_type = st.selectbox("Chart type", ["Line", "Area", "Bar"])
    trend = revenue_trend(comparison_frame, granularity, start_date=start, end_date=end)
    if trend.empty:
        st.info("Không có dữ liệu để tổng hợp.")
        return
    long = trend.melt(
        id_vars=["Period", "PartialPeriod"],
        value_vars=["GrossRevenue", "ReturnValue", "NetRevenue"],
        var_name="Revenue Type", value_name="Revenue",
    )
    if chart_type == "Area":
        figure = px.area(long, x="Period", y="Revenue", color="Revenue Type", hover_data=["PartialPeriod"])
    elif chart_type == "Bar":
        figure = px.bar(long, x="Period", y="Revenue", color="Revenue Type", barmode="group", hover_data=["PartialPeriod"])
    else:
        figure = px.line(long, x="Period", y="Revenue", color="Revenue Type", markers=True, hover_data=["PartialPeriod"])
    figure.update_layout(height=360, margin=dict(l=10, r=10, t=15, b=10), legend_title_text="")
    st.plotly_chart(figure, use_container_width=True)
    st.dataframe(trend, use_container_width=True, hide_index=True)
    if trend["PartialPeriod"].any():
        st.caption("PartialPeriod=True means the period is cut by the selected date window.")

    comparison = compare_revenue_period(comparison_frame, start, end)
    left, right, third = st.columns(3)
    left.metric("Selected-period Net Revenue", _money(comparison["current_revenue"]))
    right.metric("Previous-period Net Revenue", _money(comparison["previous_revenue"]))
    third.metric("Growth", _percent(comparison["growth_rate"]))
    st.caption(
        f"Policy: {comparison['comparison_policy']}; previous period "
        f"{comparison['previous_start']} to {comparison['previous_end']}. "
        f"Growth status: {comparison['growth_status']}. "
        "N/A also applies when Processed Data does not cover the complete current and previous periods."
    )
    compare_rows = pd.DataFrame([
        {
            "Period": "Previous period",
            "Gross Revenue": comparison["previous_gross_revenue"],
            "Return Value": comparison["previous_return_value"],
            "Net Revenue": comparison["previous_revenue"],
        },
        {
            "Period": "Selected period",
            "Gross Revenue": comparison["current_gross_revenue"],
            "Return Value": comparison["current_return_value"],
            "Net Revenue": comparison["current_revenue"],
        },
    ])
    compare_long = compare_rows.melt(
        id_vars="Period", var_name="Revenue Type", value_name="Revenue"
    )
    left, right = st.columns(2)
    with left:
        section_heading("Cumulative Net Revenue", "Cumulative value begins at the selected date window.")
        cumulative = px.area(trend, x="Period", y="CumulativeNetRevenue")
        cumulative.update_layout(height=300, margin=dict(l=10, r=10, t=15, b=10))
        st.plotly_chart(cumulative, use_container_width=True)
    with right:
        section_heading("Revenue Comparison", "Previous comparison period versus selected period.")
        comparison_chart = px.bar(
            compare_long, x="Period", y="Revenue", color="Revenue Type", barmode="group"
        )
        comparison_chart.update_layout(height=300, margin=dict(l=10, r=10, t=15, b=10), legend_title_text="")
        st.plotly_chart(comparison_chart, use_container_width=True)
    monthly = revenue_trend(comparison_frame, "Monthly", start_date=start, end_date=end)
    if not monthly.empty:
        section_heading("MoM / YoY Growth", "MoM uses previous month; YoY uses the same month in the previous year. Partial months, incomplete data coverage and zero baselines are unavailable.")
        st.dataframe(monthly[["Period", "MoMGrowthRate", "MoMGrowthStatus", "YoYGrowthRate", "YoYGrowthStatus", "PartialPeriod"]], use_container_width=True, hide_index=True)


def _render_products(frame: pd.DataFrame) -> None:
    result = product_analysis(frame)
    dimension = result["dimension"]
    product_result = result
    if result["all_products"].empty:
        empty_state("Product dimension unavailable", "Processed Data needs Product or StockCode for product analysis.", "▥", compact=True)
        return
    st.caption(f"Revenue contribution denominator is total eligible Net Revenue in the current filtered dataset: {_money(result['dataset_net_revenue_denominator'])}. It is not the sum of the displayed Top 10.")
    tab_labels = ["Top 10 Net Revenue", "Top 10 Gross Revenue", "Top 10 Quantity", "Bottom 10 Net Revenue", "Pareto 80/20", "Category"]
    tabs = st.tabs(tab_labels)
    datasets = [
        result["top_net_revenue"], result["top_gross_revenue"], result["top_quantity_sold"],
        result["bottom_net_revenue"], result["pareto"], result["categories"],
    ]
    sort_columns = ["NetRevenue", "GrossRevenue", "QuantitySold", "NetRevenue", "CumulativeRevenueShare", "NetRevenue"]
    for tab, data, sort_col in zip(tabs, datasets, sort_columns):
        with tab:
            if data.empty:
                st.info("Không có dữ liệu phù hợp với bộ lọc hiện tại.")
                continue
            if sort_col in data.columns and data is not result["bottom_net_revenue"]:
                st.dataframe(data, use_container_width=True, hide_index=True)
            else:
                st.dataframe(data, use_container_width=True, hide_index=True)
            if dimension in data.columns and sort_col in data.columns:
                chart_data = data.sort_values(sort_col, ascending=(data is result["bottom_net_revenue"]))
                chart = px.bar(chart_data, x=sort_col, y=dimension, orientation="h")
                chart.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="")
                st.plotly_chart(chart, use_container_width=True)


def _render_customers(frame: pd.DataFrame) -> None:
    result = customer_analysis(frame)
    if "CustomerID" not in frame.columns:
        st.info("Customer analysis is unavailable because CustomerID is missing.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{result['total_customers']:,}")
    c2.metric("Total Orders", f"{result['total_orders']:,}")
    c3.metric("Average Spending", _money(result["average_spending"]))
    c4.metric("Purchase Frequency", _money(result["purchase_frequency"]))
    st.metric("Repeat Customer Rate", _percent(result["repeat_customer_rate"]))
    st.caption(
        f"Total Orders includes all eligible sale invoices ({result['total_orders']:,}); "
        f"{result['customer_attributed_orders']:,} of those invoices are attributed to valid CustomerID values. "
        "Customer spending, purchase frequency and repeat rate use valid CustomerID values only."
    )
    st.caption(f"Revenue contribution denominator: total eligible Net Revenue {_money(result['revenue_denominator'])}; NULL, blank and Unknown CustomerID are excluded from the customer list.")
    customers = result["customers"]
    if customers.empty:
        st.info("Không có CustomerID hợp lệ trong phạm vi lọc.")
        return
    top = customers.head(10)
    chart = px.bar(top.sort_values("CustomerRevenue"), x="CustomerRevenue", y="CustomerID", orientation="h")
    chart.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="")
    st.plotly_chart(chart, use_container_width=True)
    st.dataframe(top, use_container_width=True, hide_index=True)


def _render_geography(frame: pd.DataFrame) -> None:
    result = geographic_analysis(frame)
    if "Country" not in frame.columns:
        st.info("Geographic analysis is unavailable because Country is missing.")
        return
    countries = result["countries"]
    if countries.empty:
        st.info("Không có quốc gia hợp lệ trong bộ lọc.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Markets", f"{len(countries):,}")
    c2.metric("Orders", f"{int(countries['Orders'].sum()):,}")
    c3.metric("Net Revenue", _money(countries["NetRevenue"].sum()))
    left, right = st.columns(2)
    with left:
        chart = px.bar(result["top_markets"].sort_values("NetRevenue"), x="NetRevenue", y="Country", orientation="h")
        chart.update_layout(height=370, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="")
        st.plotly_chart(chart, use_container_width=True)
    with right:
        positive = countries.loc[countries["NetRevenue"] > 0]
        if not positive.empty:
            chart = px.treemap(positive, path=["Country"], values="NetRevenue")
            chart.update_layout(height=370, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(chart, use_container_width=True)
        else:
            st.info("Treemap requires positive net revenue.")


def _render_orders(frame: pd.DataFrame) -> None:
    result = order_analysis(frame)
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Orders", f"{result['total_orders']:,}")
    c2.metric("Average Order Value", _money(result["average_order_value"]))
    c3.metric("Average Items per Order", _money(result["average_items_per_order"]))
    st.caption("Orders are distinct nonblank InvoiceNo values containing at least one valid NORMAL_SALE. Cancelled and unknown-adjustment-only invoices are excluded. Confirmed return values reduce the matching order's value; return-only invoices are not additional orders.")
    orders = result["orders"]
    if orders.empty:
        st.info("Không có đơn hàng hợp lệ trong phạm vi lọc.")
        return
    left, right = st.columns(2)
    with left:
        chart = px.histogram(orders, x="OrderRevenue", nbins=20, title="Order Value Distribution")
        chart.update_layout(height=330, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(chart, use_container_width=True)
    with right:
        frequency = result["order_frequency"]
        chart = px.bar(frequency, x="Period", y="Orders", title="Orders over Time")
        chart.update_layout(height=330, margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(chart, use_container_width=True)
    st.dataframe(orders, use_container_width=True, hide_index=True)


def _render_exports(frame: pd.DataFrame, start: date, end: date, comparison_frame: pd.DataFrame) -> None:
    section_heading("CSV Export", "Every download is generated from the current dataset, Processing ID and shared filters.")
    tables = export_tables(frame, start_date=start, end_date=end, comparison_frame=comparison_frame)
    labels = [
        ("filtered_analytics_records", "Filtered records"),
        ("monthly_revenue_summary", "Monthly revenue"),
        ("product_ranking", "Product ranking"),
        ("customer_ranking", "Customer ranking"),
        ("country_ranking", "Country ranking"),
    ]
    columns = st.columns(len(labels))
    for column, (key, label) in zip(columns, labels):
        csv_bytes = export_csv_bytes(tables[key])
        with column:
            st.download_button(
                f"Download {label}",
                data=csv_bytes,
                file_name=f"salesinsight_{key}.csv",
                mime="text/csv",
                key=f"export_{key}",
                use_container_width=True,
            )


def render() -> None:
    page_header(
        "ANALYSIS / SALES",
        "Sales analytics",
        "Descriptive, diagnostic and business performance analytics using an exact successful Phase 3 ETL run.",
    )
    render_page_feedback("sales_analytics")
    storage = st.session_state.get("storage_backend")
    if storage is None:
        st.error("Storage chưa sẵn sàng. Hãy kiểm tra cấu hình Local Storage hoặc SQL Server.")
        return
    try:
        service = AnalyticsService(storage)
        selection = _select_dataset_and_run(service)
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

    st.caption(
        f"Dataset: {loaded.dataset.get('name', dataset_id)} · Processing ID: {processing_id} · "
        f"ETL completed: {run.get('completed_at') or run.get('started_at') or 'N/A'}"
    )
    for warning in loaded.warnings:
        st.warning(warning)

    controls = _render_filters(loaded.frame, dataset_id, processing_id)
    if controls is None:
        return
    filters, requested_range, effective_range, period_mode = controls
    filtered = apply_analytics_filters(loaded.frame, filters)
    comparison_filters = AnalyticsFilters(
        product=filters.product,
        category=filters.category,
        country=filters.country,
        customer=filters.customer,
        transaction_type=filters.transaction_type,
    )
    comparison_frame = apply_analytics_filters(loaded.frame, comparison_filters)
    start, end = effective_range
    if filtered.empty:
        st.warning("No records match the current filters. Reset filters or choose a broader date range.")
        _render_exports(filtered, start, end, comparison_frame)
        return

    source_start, source_end = date_bounds(loaded.frame)
    st.caption(
        f"Applied date window: {start} → {end} · Date mode: {period_mode} · "
        f"Processed Data date coverage: {source_start} → {source_end} · "
        f"Records after all filters: {len(filtered):,}"
    )
    overview, revenue, products, customers, geography, orders = st.tabs([
        "Executive Overview", "Revenue Analysis", "Product Analysis",
        "Customer Analysis", "Geographic Analysis", "Order Analysis",
    ])
    with overview:
        _render_overview(filtered, comparison_frame, start, end)
    with revenue:
        _render_revenue(filtered, comparison_frame, start, end)
    with products:
        _render_products(filtered)
    with customers:
        _render_customers(filtered)
    with geography:
        _render_geography(filtered)
    with orders:
        _render_orders(filtered)
    st.divider()
    _render_exports(filtered, start, end, comparison_frame)
