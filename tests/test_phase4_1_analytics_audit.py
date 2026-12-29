from __future__ import annotations

import pandas as pd
import pytest

from src.services.analytics_service import (
    AnalyticsDataError,
    AnalyticsFilters,
    AnalyticsService,
    apply_analytics_filters,
    compare_revenue_period,
    customer_analysis,
    executive_kpis,
    export_csv_bytes,
    export_tables,
    geographic_analysis,
    order_analysis,
    prepare_analytics_frame,
    product_analysis,
    resolve_date_window,
    revenue_trend,
)


def raw_processed() -> pd.DataFrame:
    """Small, deterministic ledger with independently hand-calculated totals."""
    return pd.DataFrame({
        "InvoiceNo": ["S001", "S002", "S003", "S003", "S004", "U005", "C006", "S005", "S006"],
        "InvoiceDate": [
            "2025-01-01", "2025-01-31", "2025-02-01", "2025-02-01",
            "2025-02-15", "2025-02-16", "2025-02-17", "2025-02-20", "2025-02-25",
        ],
        "Quantity": [2, 1, 1, -1, 4, -3, 1, 1, 1],
        "UnitPrice": [10, 20, 30, 5, 5, 2, 100, 10, 5],
        "Product": ["Widget", "Book", "Widget", "Widget", "Cable", "Adjustment", "Cancelled", "Adapter", "Unknown item"],
        "StockCode": ["W1", "B1", "W1", "W1", "C1", "ADJ", "CX", "A1", "UX"],
        "Category": ["Gadgets", "Stationery", "Gadgets", "Gadgets", "Accessories", "Other", "Other", "Accessories", "Other"],
        "CustomerID": ["C1", "C1", "C2", "C2", "C3", "C99", "C4", "C4", "Unknown"],
        "Country": ["US", "US", "CA", "CA", "GB", "FR", "AU", "AU", "Unknown"],
        "IsCancelled": [False, False, False, False, False, False, True, False, False],
        "LineType": [
            "NORMAL_SALE", "NORMAL_SALE", "NORMAL_SALE", "RETURN_TRANSACTION",
            "NORMAL_SALE", "UNKNOWN_ADJUSTMENT", "CANCELLED_TRANSACTION",
            "NORMAL_SALE", "NORMAL_SALE",
        ],
        "LineAmount": [20, 20, 30, -5, 20, -6, 100, 10, 5],
        "GrossRevenue": [20, 20, 30, 0, 20, 0, 0, 10, 5],
        "ReturnValue": [0, 0, 0, 5, 0, 0, 0, 0, 0],
        "ReturnValueStatus": [
            "NOT_A_RETURN", "NOT_A_RETURN", "NOT_A_RETURN",
            "CALCULATED_FROM_EXPLICIT_MARKER", "NOT_A_RETURN", "NOT_A_RETURN",
            "NOT_A_RETURN", "NOT_A_RETURN", "NOT_A_RETURN",
        ],
        # Deliberately corrupted for S001: service must retain and flag this value.
        "NetRevenue": [500, 20, 30, -5, 20, 0, 0, 10, 5],
    })


@pytest.fixture()
def analytics_frame():
    frame, warnings = prepare_analytics_frame(raw_processed())
    return frame, warnings


def add_coverage_marker(frame: pd.DataFrame, day: str) -> pd.DataFrame:
    row = frame.iloc[[0]].copy()
    row["InvoiceNo"] = f"COVERAGE-{day}"
    row["InvoiceDate"] = pd.Timestamp(day)
    row["Quantity"] = 0
    row["UnitPrice"] = 0
    row["Product"] = "Unknown"
    row["StockCode"] = "COVERAGE"
    row["Category"] = "Unknown"
    row["CustomerID"] = "Unknown"
    row["Country"] = "Unknown"
    row["IsCancelled"] = False
    row["LineType"] = "UNKNOWN_ADJUSTMENT"
    row["LineAmount"] = 0.0
    for column in [
        "GrossRevenue", "ReturnValue", "NetRevenue",
        "StoredGrossRevenue", "StoredReturnValue", "StoredNetRevenue",
        "GrossRevenueDifference", "ReturnValueDifference", "NetRevenueDifference",
    ]:
        if column in row.columns:
            row[column] = 0.0
    for column in [
        "GrossRevenueInconsistent", "ReturnValueInconsistent", "NetRevenueInconsistent",
        "_IsNormalSale", "_IsConfirmedReturn", "_IsRevenueEligible",
    ]:
        if column in row.columns:
            row[column] = False
    for column in ["_QuantitySold", "_NetRevenueForAnalytics", "_GrossRevenueForAnalytics", "_ReturnValueForAnalytics"]:
        if column in row.columns:
            row[column] = 0.0
    return pd.concat([frame, row], ignore_index=True)


def test_financial_definitions_and_stored_net_mismatch_are_auditable(analytics_frame):
    frame, warnings = analytics_frame
    assert frame["GrossRevenue"].sum() == pytest.approx(105)
    assert frame["ReturnValue"].sum() == pytest.approx(5)
    assert frame["NetRevenue"].sum() == pytest.approx(100)
    mismatch = frame.loc[frame["NetRevenueInconsistent"]]
    assert mismatch["InvoiceNo"].tolist() == ["S001"]
    assert mismatch.iloc[0]["StoredNetRevenue"] == pytest.approx(500)
    assert mismatch.iloc[0]["NetRevenue"] == pytest.approx(20)
    assert mismatch.iloc[0]["NetRevenueDifference"] == pytest.approx(480)
    assert any("Stored NetRevenue lệch" in message for message in warnings)


def test_stored_gross_and_unconfirmed_return_values_are_flagged_and_not_trusted():
    source = raw_processed()
    source.loc[0, "GrossRevenue"] = 999
    source.loc[1, "ReturnValue"] = 7
    frame, warnings = prepare_analytics_frame(source)
    gross_row = frame.loc[frame["InvoiceNo"] == "S001"].iloc[0]
    return_row = frame.loc[frame["InvoiceNo"] == "S002"].iloc[0]
    assert gross_row["GrossRevenue"] == pytest.approx(20)
    assert bool(gross_row["GrossRevenueInconsistent"]) is True
    assert gross_row["GrossRevenueDifference"] == pytest.approx(979)
    assert return_row["ReturnValue"] == 0
    assert bool(return_row["ReturnValueInconsistent"]) is True
    assert any("Stored GrossRevenue lệch" in warning for warning in warnings)
    assert any("Stored ReturnValue không khớp" in warning for warning in warnings)


def test_return_value_disabled_by_etl_is_reported_as_unavailable_not_zero_activity():
    source = raw_processed()
    source.loc[3, "ReturnValueStatus"] = "NOT_CALCULATED_POLICY_DISABLED"
    source.loc[3, "ReturnValue"] = 0
    frame, warnings = prepare_analytics_frame(source)
    assert frame.loc[frame["LineType"] == "RETURN_TRANSACTION", "ReturnValue"].sum() == 0
    assert any("không bật chính sách tính Return Value" in warning for warning in warnings)


def test_cancelled_and_unknown_adjustments_never_enter_sales_revenue(analytics_frame):
    frame, _ = analytics_frame
    cancelled = frame.loc[frame["InvoiceNo"] == "C006"].iloc[0]
    adjustment = frame.loc[frame["InvoiceNo"] == "U005"].iloc[0]
    assert cancelled["LineType"] == "CANCELLED_TRANSACTION"
    assert cancelled["GrossRevenue"] == 0
    assert adjustment["LineType"] == "UNKNOWN_ADJUSTMENT"
    assert adjustment["ReturnValue"] == 0
    assert adjustment["GrossRevenue"] == 0
    assert frame["_GrossRevenueForAnalytics"].sum() == pytest.approx(105)


def test_negative_quantity_without_confirmed_return_status_is_not_returned():
    frame = raw_processed()
    frame.loc[5, "LineType"] = "UNKNOWN_ADJUSTMENT"
    frame.loc[5, "ReturnValue"] = 6
    frame.loc[5, "ReturnValueStatus"] = "NOT_CALCULATED_POLICY_DISABLED"
    prepared, _ = prepare_analytics_frame(frame)
    assert prepared.loc[5, "ReturnValue"] == 0
    assert prepared["_IsConfirmedReturn"].sum() == 1


def test_executive_kpis_use_authoritative_net_and_unique_invoice_numbers(analytics_frame):
    frame, _ = analytics_frame
    kpis = executive_kpis(frame, pd.Timestamp("2025-01-01").date(), pd.Timestamp("2025-02-28").date())
    assert kpis["gross_revenue"] == pytest.approx(105)
    assert kpis["return_value"] == pytest.approx(5)
    assert kpis["net_revenue"] == pytest.approx(100)
    assert kpis["total_orders"] == 6
    assert kpis["total_quantity_sold"] == pytest.approx(10)
    assert kpis["total_customers"] == 4
    assert kpis["average_order_value"] == pytest.approx(100 / 6)


def test_executive_average_order_value_matches_order_analysis_with_return_only_invoice():
    source = raw_processed()
    return_only = {
        "InvoiceNo": "R-ONLY",
        "InvoiceDate": "2025-02-27",
        "Quantity": -1,
        "UnitPrice": 5,
        "Product": "Widget",
        "StockCode": "W1",
        "Category": "Gadgets",
        "CustomerID": "C1",
        "Country": "US",
        "IsCancelled": False,
        "LineType": "RETURN_TRANSACTION",
        "LineAmount": -5,
        "GrossRevenue": 0,
        "ReturnValue": 5,
        "ReturnValueStatus": "CALCULATED_FROM_EXPLICIT_MARKER",
        "NetRevenue": -5,
    }
    source = pd.concat([source, pd.DataFrame([return_only])], ignore_index=True)
    frame, _ = prepare_analytics_frame(source)
    kpis = executive_kpis(frame)
    orders = order_analysis(frame)
    assert kpis["net_revenue"] == pytest.approx(95)
    assert kpis["total_orders"] == 6
    assert kpis["average_order_value"] == pytest.approx(100 / 6)
    assert kpis["average_order_value"] == pytest.approx(orders["average_order_value"])


def test_full_month_comparison_uses_previous_full_calendar_month(analytics_frame):
    frame, _ = analytics_frame
    frame = add_coverage_marker(frame, "2025-02-28")
    result = compare_revenue_period(frame, pd.Timestamp("2025-02-01").date(), pd.Timestamp("2025-02-28").date())
    assert result["current_revenue"] == pytest.approx(60)
    assert result["previous_revenue"] == pytest.approx(40)
    assert result["growth_rate"] == pytest.approx(50.0)
    assert result["comparison_policy"] == "previous full calendar month"
    assert str(result["previous_start"]) == "2025-01-01"
    assert str(result["previous_end"]) == "2025-01-31"


def test_revenue_comparison_exposes_exact_gross_return_net_and_cumulative_values(analytics_frame):
    frame, _ = analytics_frame
    frame = add_coverage_marker(frame, "2025-02-28")
    february = compare_revenue_period(
        frame,
        pd.Timestamp("2025-02-01").date(),
        pd.Timestamp("2025-02-28").date(),
    )
    assert february["current_gross_revenue"] == pytest.approx(65)
    assert february["current_return_value"] == pytest.approx(5)
    assert february["current_revenue"] == pytest.approx(60)
    assert february["previous_gross_revenue"] == pytest.approx(40)
    assert february["previous_return_value"] == pytest.approx(0)
    assert february["previous_revenue"] == pytest.approx(40)

    trend = revenue_trend(
        frame, "Monthly",
        start_date=pd.Timestamp("2025-01-01").date(),
        end_date=pd.Timestamp("2025-02-28").date(),
    )
    assert trend["NetRevenue"].tolist() == pytest.approx([40, 60])
    assert trend["CumulativeNetRevenue"].tolist() == pytest.approx([40, 100])


def test_custom_range_compares_with_equal_length_previous_period(analytics_frame):
    frame, _ = analytics_frame
    result = compare_revenue_period(frame, pd.Timestamp("2025-02-01").date(), pd.Timestamp("2025-02-15").date())
    assert result["current_revenue"] == pytest.approx(45)
    assert result["previous_revenue"] == pytest.approx(20)
    assert result["growth_rate"] == pytest.approx(125.0)
    assert result["comparison_policy"] == "previous equal-length date range"
    assert str(result["previous_start"]) == "2025-01-17"
    assert str(result["previous_end"]) == "2025-01-31"


def test_incomplete_source_date_coverage_makes_period_growth_unavailable(analytics_frame):
    frame, _ = analytics_frame
    result = compare_revenue_period(
        frame,
        pd.Timestamp("2025-02-01").date(),
        pd.Timestamp("2025-02-28").date(),
    )
    assert result["coverage_complete"] is False
    assert result["growth_rate"] is None
    assert result["growth_status"] == "INCOMPLETE_DATA_COVERAGE"

    trend = revenue_trend(
        frame, "Monthly",
        start_date=pd.Timestamp("2025-02-01").date(),
        end_date=pd.Timestamp("2025-02-28").date(),
    )
    assert trend.loc[0, "MoMGrowthRate"] is None or pd.isna(trend.loc[0, "MoMGrowthRate"])
    assert trend.loc[0, "MoMGrowthStatus"] == "INCOMPLETE_DATA_COVERAGE"


def test_zero_previous_revenue_means_growth_unavailable_not_zero(analytics_frame):
    frame, _ = analytics_frame
    frame = add_coverage_marker(frame, "2024-12-01")
    result = compare_revenue_period(frame, pd.Timestamp("2025-01-01").date(), pd.Timestamp("2025-01-31").date())
    assert result["previous_revenue"] == 0
    assert result["growth_rate"] is None
    assert result["growth_available"] is False
    assert result["growth_status"] == "ZERO_BASELINE"


def test_negative_baseline_uses_absolute_denominator_and_never_infinity(analytics_frame):
    frame, _ = analytics_frame
    modified = frame.copy()
    modified.loc[modified["InvoiceDate"].dt.month == 1, "_NetRevenueForAnalytics"] = -10
    modified = add_coverage_marker(modified, "2025-02-28")
    result = compare_revenue_period(modified, pd.Timestamp("2025-02-01").date(), pd.Timestamp("2025-02-28").date())
    assert result["growth_rate"] == pytest.approx(400.0)
    assert pd.notna(result["growth_rate"])
    assert abs(result["growth_rate"]) != float("inf")


def test_monthly_growth_uses_absolute_baseline_for_negative_previous_period(analytics_frame):
    frame, _ = analytics_frame
    modified = frame.copy()
    modified.loc[modified["InvoiceDate"].dt.month == 1, "_NetRevenueForAnalytics"] = -40
    modified = add_coverage_marker(modified, "2025-02-28")
    trend = revenue_trend(
        modified, "Monthly",
        start_date=pd.Timestamp("2025-01-01").date(),
        end_date=pd.Timestamp("2025-02-28").date(),
    )
    assert trend.loc[1, "MoMGrowthRate"] == pytest.approx(175.0)
    assert trend.loc[1, "MoMGrowthStatus"] == "AVAILABLE"
    assert pd.isna(trend.loc[0, "MoMGrowthRate"])
    assert trend.loc[0, "MoMGrowthStatus"] == "INCOMPLETE_DATA_COVERAGE"


def test_partial_month_revenue_uses_only_selected_dates_and_growth_is_unavailable(analytics_frame):
    frame, _ = analytics_frame
    trend = revenue_trend(
        frame, "Monthly",
        start_date=pd.Timestamp("2025-02-01").date(),
        end_date=pd.Timestamp("2025-02-15").date(),
    )
    assert len(trend) == 1
    assert trend.loc[0, "GrossRevenue"] == pytest.approx(50)
    assert trend.loc[0, "ReturnValue"] == pytest.approx(5)
    assert trend.loc[0, "NetRevenue"] == pytest.approx(45)
    assert bool(trend.loc[0, "PartialPeriod"]) is True
    assert pd.isna(trend.loc[0, "MoMGrowthRate"])
    assert trend.loc[0, "MoMGrowthStatus"] == "PARTIAL_PERIOD"
    assert trend.loc[0, "YoYGrowthStatus"] == "PARTIAL_PERIOD"


def test_partial_calendar_periods_are_explicit_and_full_month_mode_expands_range(analytics_frame):
    frame, _ = analytics_frame
    start, end = resolve_date_window(
        pd.Timestamp("2025-01-15").date(),
        pd.Timestamp("2025-02-15").date(),
        "Selected date range",
    )
    partial = revenue_trend(frame, "Monthly", start_date=start, end_date=end)
    assert partial["PartialPeriod"].tolist() == [True, True]
    expanded = resolve_date_window(
        pd.Timestamp("2025-01-15").date(),
        pd.Timestamp("2025-02-15").date(),
        "Full calendar months",
    )
    assert expanded == (pd.Timestamp("2025-01-01").date(), pd.Timestamp("2025-02-28").date())
    full = revenue_trend(frame, "Monthly", start_date=expanded[0], end_date=expanded[1])
    assert full["PartialPeriod"].tolist() == [False, False]


def test_date_filter_returns_only_the_selected_date_range(analytics_frame):
    frame, _ = analytics_frame
    selected = apply_analytics_filters(frame, AnalyticsFilters(
        start_date=pd.Timestamp("2025-02-01").date(),
        end_date=pd.Timestamp("2025-02-15").date(),
    ))
    assert selected["InvoiceNo"].tolist() == ["S003", "S003", "S004"]
    assert selected["NetRevenue"].sum() == pytest.approx(45)


def test_product_contribution_uses_total_dataset_denominator_not_top_n(analytics_frame):
    frame, _ = analytics_frame
    products = product_analysis(frame)
    assert products["dimension"] == "Product"
    assert products["dataset_net_revenue_denominator"] == pytest.approx(100)
    widget = products["all_products"].loc[products["all_products"]["Product"] == "Widget"].iloc[0]
    assert widget["GrossRevenue"] == pytest.approx(50)
    assert widget["ReturnValue"] == pytest.approx(5)
    assert widget["NetRevenue"] == pytest.approx(45)
    assert widget["Orders"] == 2
    assert widget["RevenueContribution"] == pytest.approx(45.0)
    top_one = products["all_products"].head(1)
    assert top_one["RevenueContribution"].sum() == pytest.approx(45.0)
    assert top_one["RevenueContribution"].sum() != pytest.approx(100.0)


def test_product_analysis_provides_all_top_bottom_and_pareto_views(analytics_frame):
    frame, _ = analytics_frame
    result = product_analysis(frame)
    assert result["top_net_revenue"].iloc[0]["Product"] == "Widget"
    assert set(result["top_gross_revenue"]["Product"]) >= {"Widget", "Book"}
    assert result["top_quantity_sold"].iloc[0]["Product"] == "Cable"
    assert result["bottom_net_revenue"].iloc[0]["Product"] == "Unknown item"
    assert {"ParetoRevenueShare", "CumulativeRevenueShare", "ParetoCore"}.issubset(result["pareto"].columns)
    assert result["pareto"].iloc[-1]["CumulativeRevenueShare"] == pytest.approx(1.0)


def test_product_falls_back_to_stockcode_when_product_values_are_missing(analytics_frame):
    frame, _ = analytics_frame
    frame["Product"] = "Unknown"
    result = product_analysis(frame)
    assert result["dimension"] == "StockCode"
    assert not result["all_products"].empty


def test_category_analysis_is_available_when_category_exists(analytics_frame):
    frame, _ = analytics_frame
    result = product_analysis(frame)
    assert {"Gadgets", "Stationery", "Accessories"}.issubset(set(result["categories"]["Category"]))


def test_customer_repeat_rate_and_customer_ranking_are_exact(analytics_frame):
    frame, _ = analytics_frame
    result = customer_analysis(frame)
    assert result["total_customers"] == 4
    assert result["total_orders"] == 6
    assert result["customer_attributed_orders"] == 5
    assert result["average_spending"] == pytest.approx(23.75)
    assert result["purchase_frequency"] == pytest.approx(1.25)
    assert result["repeat_customer_rate"] == pytest.approx(25.0)
    assert result["customers"].iloc[0]["CustomerID"] == "C1"
    assert result["customers"].loc[result["customers"]["CustomerID"] == "C2", "CustomerRevenue"].iloc[0] == pytest.approx(25)
    assert "Unknown" not in set(result["customers"]["CustomerID"])


def test_customer_total_orders_include_unattributed_sales_but_purchase_frequency_does_not():
    frame = raw_processed()
    frame["CustomerID"] = "Unknown"
    prepared, _ = prepare_analytics_frame(frame)
    result = customer_analysis(prepared)
    assert result["total_orders"] == 6
    assert result["customer_attributed_orders"] == 0
    assert result["total_customers"] == 0
    assert result["purchase_frequency"] is None
    assert result["repeat_customer_rate"] is None


def test_customer_metrics_degrade_gracefully_without_customer_id(analytics_frame):
    frame, _ = analytics_frame
    frame = frame.drop(columns=["CustomerID"])
    result = customer_analysis(frame)
    assert result["total_customers"] == 0
    assert result["customers"].empty
    assert result["repeat_customer_rate"] is None


def test_geographic_analysis_uses_only_real_country_values(analytics_frame):
    frame, _ = analytics_frame
    result = geographic_analysis(frame)
    countries = result["countries"].set_index("Country")
    assert set(countries.index) == {"US", "CA", "GB", "AU"}
    assert countries.loc["US", "NetRevenue"] == pytest.approx(40)
    assert countries.loc["US", "Orders"] == 2
    assert countries.loc["CA", "NetRevenue"] == pytest.approx(25)
    assert countries.loc["CA", "QuantitySold"] == pytest.approx(1)
    assert countries["RevenueContribution"].sum() == pytest.approx(95.0)


def test_order_analysis_uses_unique_invoices_and_applies_confirmed_returns(analytics_frame):
    frame, _ = analytics_frame
    result = order_analysis(frame)
    assert result["total_orders"] == 6
    assert result["average_order_value"] == pytest.approx(100 / 6)
    assert result["average_items_per_order"] == pytest.approx(10 / 6)
    s003 = result["orders"].loc[result["orders"]["InvoiceNo"] == "S003"].iloc[0]
    assert s003["GrossRevenue"] == pytest.approx(30)
    assert s003["ReturnValue"] == pytest.approx(5)
    assert s003["OrderRevenue"] == pytest.approx(25)
    assert result["order_frequency"].set_index("Period").loc[pd.Timestamp("2025-01-01"), "Orders"] == 2


def test_shared_filters_apply_all_dimensions_consistently(analytics_frame):
    frame, _ = analytics_frame
    selected = apply_analytics_filters(frame, AnalyticsFilters(
        start_date=pd.Timestamp("2025-02-01").date(),
        end_date=pd.Timestamp("2025-02-28").date(),
        product="Widget",
        category="Gadgets",
        country="CA",
        customer="C2",
        transaction_type="RETURN_TRANSACTION",
    ))
    assert len(selected) == 1
    assert selected.iloc[0]["InvoiceNo"] == "S003"
    assert selected.iloc[0]["ReturnValue"] == 5


def test_empty_filter_results_return_empty_analytics_and_export(analytics_frame):
    frame, _ = analytics_frame
    empty = apply_analytics_filters(frame, AnalyticsFilters(country="Mars"))
    assert empty.empty
    assert product_analysis(empty)["all_products"].empty
    assert customer_analysis(empty)["customers"].empty
    assert geographic_analysis(empty)["countries"].empty
    assert order_analysis(empty)["orders"].empty
    assert export_csv_bytes(empty).startswith(b"\xef\xbb\xbf")


def test_csv_exports_are_utf8_sig_and_only_contain_supplied_filtered_rows(analytics_frame):
    frame, _ = analytics_frame
    filtered = apply_analytics_filters(frame, AnalyticsFilters(country="US"))
    data = export_csv_bytes(filtered)
    assert data.startswith(b"\xef\xbb\xbf")
    decoded = data.decode("utf-8-sig")
    assert "S001" in decoded and "S002" in decoded
    assert "S003" not in decoded
    tables = export_tables(filtered, pd.Timestamp("2025-01-01").date(), pd.Timestamp("2025-02-28").date())
    assert set(tables) >= {
        "filtered_analytics_records", "monthly_revenue_summary",
        "product_ranking", "customer_ranking", "country_ranking",
    }
    assert tables["product_ranking"]["NetRevenue"].sum() == pytest.approx(40)


def test_missing_optional_dimensions_warn_and_keep_financial_metrics(analytics_frame):
    frame, _ = analytics_frame
    minimal = frame[["InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice", "LineType", "IsCancelled", "LineAmount"]].copy()
    prepared, warnings = prepare_analytics_frame(minimal)
    assert prepared["GrossRevenue"].sum() == pytest.approx(105)
    assert any("Thiếu cột tùy chọn" in warning for warning in warnings)
    assert customer_analysis(prepared)["customers"].empty
    assert geographic_analysis(prepared)["countries"].empty


def test_storage_service_still_reads_one_successful_processing_id_and_never_raw():
    frame = raw_processed()
    normalized, _ = prepare_analytics_frame(frame)

    class Storage:
        def __init__(self):
            self.raw_called = False
            self.processed_ids = []

        def list_datasets(self):
            return [{"id": "dataset-a", "name": "Test"}]

        def list_etl_runs(self, dataset_id):
            return [
                {"dataset_id": dataset_id, "processing_id": "p1", "status": "SUCCEEDED"},
                {"dataset_id": dataset_id, "processing_id": "p2", "status": "FAILED"},
            ]

        def read_processed_frame(self, dataset_id, processing_id):
            self.processed_ids.append(processing_id)
            return frame.copy(deep=True)

        def read_raw_bytes(self, dataset_id):
            self.raw_called = True
            raise AssertionError("Must not read Raw Data")

    storage = Storage()
    loaded = AnalyticsService(storage).load_processed_data("dataset-a", "p1")
    assert loaded.processing_run["processing_id"] == "p1"
    assert storage.processed_ids == ["p1"]
    assert storage.raw_called is False
