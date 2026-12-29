from __future__ import annotations

import pandas as pd
import pytest

from src.services.analytics_service import prepare_analytics_frame
from src.services.business_insights_service import BusinessInsightsError, generate_business_insights


def synthetic_processed() -> pd.DataFrame:
    return pd.DataFrame({
        "InvoiceNo": ["J01", "J02", "F01", "F01", "F02"],
        "InvoiceDate": ["2025-01-01", "2025-01-31", "2025-02-01", "2025-02-01", "2025-02-28"],
        "Quantity": [2, 1, 1, -1, 1],
        "UnitPrice": [10, 10, 20, 5, 10],
        "Product": ["Widget", "Cable", "Widget", "Widget", "Cable"],
        "StockCode": ["W1", "C1", "W1", "W1", "C1"],
        "Category": ["Gadgets", "Accessories", "Gadgets", "Gadgets", "Accessories"],
        "CustomerID": ["C-A", "C-B", "C-A", "C-A", "C-B"],
        "Country": ["US", "US", "CA", "CA", "CA"],
        "IsCancelled": [False] * 5,
        "LineType": ["NORMAL_SALE", "NORMAL_SALE", "NORMAL_SALE", "RETURN_TRANSACTION", "NORMAL_SALE"],
        "LineAmount": [20, 10, 20, -5, 10],
        "GrossRevenue": [20, 10, 20, 0, 10],
        "ReturnValue": [0, 0, 0, 5, 0],
        "ReturnValueStatus": ["NOT_A_RETURN", "NOT_A_RETURN", "NOT_A_RETURN", "CALCULATED_FROM_EXPLICIT_MARKER", "NOT_A_RETURN"],
        "NetRevenue": [20, 10, 20, -5, 10],
    })


@pytest.fixture()
def analytics_frame():
    frame, _ = prepare_analytics_frame(synthetic_processed())
    return frame


def find_insight(result, category: str):
    return next(item for item in result["insights"] if item["category"] == category)


def test_revenue_movement_compares_latest_complete_month_with_previous_month(analytics_frame):
    result = generate_business_insights(analytics_frame)
    insight = find_insight(result, "Revenue")
    assert "decreased by 16.67%" in insight["title"]
    assert "Feb 2025 Net Revenue: 25.00" in insight["evidence"]
    assert "Previous full month Net Revenue: 30.00" in insight["evidence"]
    assert result["summary"]["net_revenue"] == pytest.approx(55)


def test_return_insight_uses_confirmed_positive_return_value_only(analytics_frame):
    result = generate_business_insights(analytics_frame)
    insight = find_insight(result, "Returns")
    assert "Confirmed Return Value: 5.00" in insight["evidence"]
    assert "Return Value / Gross Revenue: 8.33% of Gross Revenue" in insight["evidence"]


def test_product_insight_uses_full_filtered_revenue_denominator(analytics_frame):
    result = generate_business_insights(analytics_frame)
    insight = find_insight(result, "Product")
    assert insight["title"] == "Highest product Net Revenue: Widget"
    assert "Net Revenue: 35.00" in insight["evidence"]
    assert "Revenue contribution: 63.64% of eligible filtered Net Revenue" in insight["evidence"]


def test_customer_insights_describe_observed_repeat_purchases_not_new_cohorts(analytics_frame):
    result = generate_business_insights(analytics_frame)
    insight = find_insight(result, "Customer")
    assert "Valid customers: 2" in insight["evidence"]
    assert "Customers with at least 2 observed sale invoices: 2" in insight["evidence"]
    assert "Repeat customer rate in this Processing ID/date window: 100.00%" in insight["evidence"]
    assert "not necessarily newly acquired" in insight["interpretation"]


def test_geographic_insight_uses_actual_country_values_only(analytics_frame):
    result = generate_business_insights(analytics_frame)
    insight = find_insight(result, "Geography")
    assert insight["title"] == "Top observed market: US"
    assert "Net Revenue: 30.00" in insight["evidence"]
    assert "Revenue contribution: 54.55%" in insight["evidence"]


def test_order_insight_matches_invoice_level_order_policy(analytics_frame):
    result = generate_business_insights(analytics_frame)
    insight = find_insight(result, "Orders")
    assert "Valid sale orders: 4" in insight["evidence"]
    assert "Average Order Value: 13.75" in insight["evidence"]
    assert "Average items per order: 1.25" in insight["evidence"]


def test_incomplete_previous_month_coverage_does_not_generate_revenue_growth_insight(analytics_frame):
    february_only = analytics_frame.loc[analytics_frame["InvoiceDate"].dt.month == 2].copy()
    result = generate_business_insights(february_only)
    assert all(item["category"] != "Revenue" for item in result["insights"])


def test_forecast_insight_is_included_only_when_the_source_matches(analytics_frame):
    forecast = {
        "evaluation_status": "AVAILABLE",
        "best_model": "naive",
        "history": pd.Series(
            [20.0, 25.0, 30.0],
            index=pd.period_range("2024-10", periods=3, freq="M"),
        ),
        "selected_forecast": pd.DataFrame({"Forecast": [32.0, 34.0, 36.0]}),
    }
    stale = generate_business_insights(
        analytics_frame, forecast_result=forecast, forecast_source_matches=False
    )
    assert all(item["category"] != "Forecast" for item in stale["insights"])
    current = generate_business_insights(
        analytics_frame, forecast_result=forecast, forecast_source_matches=True
    )
    insight = find_insight(current, "Forecast")
    assert "Forecast horizon: 3 months" in insight["evidence"]
    assert current["forecast_used"] is True


def test_missing_optional_dimensions_degrade_without_inventing_entities(analytics_frame):
    minimal = analytics_frame.drop(columns=["CustomerID", "Country", "Product"])
    result = generate_business_insights(minimal)
    assert all(item["category"] not in {"Customer", "Customer value", "Geography"} for item in result["insights"])
    assert any(item["category"] == "Product" for item in result["insights"])
    assert find_insight(result, "Product")["title"] == "Highest StockCode Net Revenue: W1"


def test_forecast_insight_requires_available_validation_status(analytics_frame):
    forecast = {
        "evaluation_status": "FINAL_FIT_FAILED",
        "best_model": "naive",
        "history": pd.Series([20.0, 25.0, 30.0], index=pd.period_range("2024-10", periods=3, freq="M")),
        "selected_forecast": pd.DataFrame({"Forecast": [32.0, 34.0, 36.0]}),
    }
    result = generate_business_insights(
        analytics_frame, forecast_result=forecast, forecast_source_matches=True
    )
    assert all(item["category"] != "Forecast" for item in result["insights"])
    assert result["forecast_used"] is False

def test_source_frame_is_not_mutated_and_invalid_input_fails_clearly(analytics_frame):
    original = analytics_frame.copy(deep=True)
    generate_business_insights(analytics_frame)
    pd.testing.assert_frame_equal(analytics_frame, original)
    with pytest.raises(BusinessInsightsError, match="không rỗng"):
        generate_business_insights(pd.DataFrame())
