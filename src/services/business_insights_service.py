from __future__ import annotations

from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from src.services.analytics_service import (
    AnalyticsFilters,
    apply_analytics_filters,
    compare_revenue_period,
    customer_analysis,
    date_bounds,
    executive_kpis,
    geographic_analysis,
    order_analysis,
    product_analysis,
)
from src.services.forecasting_service import MODEL_LABELS


class BusinessInsightsError(ValueError):
    """Raised when a prepared Analytics frame cannot support business insights."""


def _insight(category, title, evidence, interpretation, action, rule):
    return {
        "category": category,
        "title": title,
        "evidence": evidence,
        "interpretation": interpretation,
        "recommended_action": action,
        "rule": rule,
    }


def _latest_complete_month_comparison(frame, start: date, end: date):
    """Compare the latest full in-range calendar month with its predecessor."""
    latest = pd.Period(end, freq="M")
    if end < latest.end_time.date():
        latest -= 1
    previous = latest - 1
    if previous.start_time.date() < start or latest.end_time.date() > end:
        return None
    comparison = compare_revenue_period(
        frame, latest.start_time.date(), latest.end_time.date()
    )
    return comparison if comparison["growth_status"] == "AVAILABLE" else None


def generate_business_insights(
    analytics_frame: pd.DataFrame,
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    forecast_result: dict[str, Any] | None = None,
    forecast_source_matches: bool = False,
) -> dict[str, Any]:
    """Create rule-based observations from one prepared Phase 4 Analytics frame.

    The frame is treated as read-only. Forecast observations are included only
    when the caller confirms that the cached experiment belongs to this exact
    Dataset and successful ETL Processing ID.
    """
    if not isinstance(analytics_frame, pd.DataFrame) or analytics_frame.empty:
        raise BusinessInsightsError("Cần một Analytics DataFrame đã chuẩn hóa và không rỗng.")

    required = {
        "InvoiceDate", "_GrossRevenueForAnalytics", "_ReturnValueForAnalytics",
        "_NetRevenueForAnalytics", "_QuantitySold", "_IsNormalSale",
        "_IsRevenueEligible", "_IsConfirmedReturn",
    }
    missing = sorted(required.difference(analytics_frame.columns))
    if missing:
        raise BusinessInsightsError(
            "Analytics frame thiếu các trường dẫn xuất bắt buộc: " + ", ".join(missing)
        )

    source_start, source_end = date_bounds(analytics_frame)
    if source_start is None or source_end is None:
        raise BusinessInsightsError("Không có InvoiceDate hợp lệ để tạo Business Insights.")

    selected_start = start_date.date() if isinstance(start_date, datetime) else start_date
    selected_end = end_date.date() if isinstance(end_date, datetime) else end_date
    selected_start = selected_start or source_start
    selected_end = selected_end or source_end
    if selected_start > selected_end:
        raise BusinessInsightsError("Ngày bắt đầu phải nhỏ hơn hoặc bằng ngày kết thúc.")

    selected = apply_analytics_filters(
        analytics_frame,
        AnalyticsFilters(start_date=selected_start, end_date=selected_end),
    )
    if selected.empty:
        return {
            "source_start": source_start, "source_end": source_end,
            "selected_start": selected_start, "selected_end": selected_end,
            "summary": {
                "gross_revenue": 0.0, "return_value": 0.0, "net_revenue": 0.0,
                "total_orders": 0, "total_customers": 0,
                "average_order_value": None, "total_quantity_sold": 0.0,
            },
            "insights": [], "forecast_used": False,
        }

    kpis = executive_kpis(selected)
    gross = float(selected["_GrossRevenueForAnalytics"].sum())
    returns = float(selected["_ReturnValueForAnalytics"].sum())
    net = float(selected["_NetRevenueForAnalytics"].sum())
    insights: list[dict[str, Any]] = []

    # Revenue movement: never compare a partial month with a full month.
    comparison = _latest_complete_month_comparison(
        analytics_frame, selected_start, selected_end
    )
    if comparison is not None:
        growth = float(comparison["growth_rate"])
        month = pd.Period(comparison["current_start"], freq="M").strftime("%b %Y")
        title = (
            f"Net Revenue was unchanged in {month}" if growth == 0
            else f"Net Revenue {'increased' if growth > 0 else 'decreased'} by {abs(growth):.2f}% in {month}"
        )
        insights.append(_insight(
            "Revenue", title,
            [
                f"{month} Net Revenue: {comparison['current_revenue']:,.2f}",
                f"Previous full month Net Revenue: {comparison['previous_revenue']:,.2f}",
                f"Growth: {growth:+.2f}%",
            ],
            "The latest fully covered calendar month is compared with the immediately preceding full month. "
            "Growth is omitted when source coverage is incomplete or the previous baseline is zero.",
            "Review product, customer and order-level movements in the same Processing ID before changing purchasing, pricing or promotion plans.",
            "Phase 4 policy: full calendar month vs previous full calendar month; "
            "growth = (current − previous) / abs(previous) × 100.",
        ))

    # Use only Phase 4's derived confirmed-return measure.
    if returns > 0:
        rate = returns / gross * 100.0 if gross > 0 else None
        rate_text = f"{rate:.2f}% of Gross Revenue" if rate is not None else "Unavailable because Gross Revenue is zero"
        insights.append(_insight(
            "Returns", "Confirmed returns are present in the selected period",
            [
                f"Confirmed Return Value: {returns:,.2f}",
                f"Gross Revenue: {gross:,.2f}",
                f"Return Value / Gross Revenue: {rate_text}",
            ],
            "Return Value is a positive deduction and includes only return transactions explicitly marked as calculated by ETL. "
            "Negative quantity alone is not treated as a return.",
            "Review return reasons and affected products in the source system; confirm the return-marker mapping remains appropriate.",
            "Sum _ReturnValueForAnalytics for confirmed returns only; divide by Gross Revenue only when Gross Revenue > 0.",
        ))

    products = product_analysis(selected)
    dimension = products["dimension"]
    top_products = products["top_net_revenue"]
    if not top_products.empty:
        top = top_products.iloc[0]
        dimension_label = "product" if dimension == "Product" else dimension
        share = top.get("RevenueContribution")
        share_text = f"{float(share):.2f}% of eligible filtered Net Revenue" if pd.notna(share) else "Unavailable because the denominator is zero"
        insights.append(_insight(
            "Product", f"Highest {dimension_label} Net Revenue: {str(top[dimension])}",
            [
                f"Net Revenue: {float(top['NetRevenue']):,.2f}",
                f"Gross Revenue: {float(top['GrossRevenue']):,.2f}",
                f"Confirmed Return Value: {float(top['ReturnValue']):,.2f}",
                f"Revenue contribution: {share_text}",
            ],
            "The product is ranked by authoritative Net Revenue. Contribution uses the full eligible filtered Net Revenue denominator, not the Top 10 sum.",
            "Review stock availability and margin for this product, and check whether revenue is broad-based across invoices.",
            "Reuse product_analysis(...)[top_net_revenue]; contribution denominator is the full eligible filtered frame.",
        ))

    pareto = products["pareto"]
    positive_total = float(products["positive_product_revenue_denominator"])
    if positive_total > 0 and not pareto.empty:
        core = pareto.loc[pareto["ParetoCore"]]
        if not core.empty:
            core_total = float(core["NetRevenue"].sum())
            core_share = core_total / positive_total * 100.0
            insights.append(_insight(
                "Product mix", "Positive product revenue has a measurable Pareto core",
                [
                    f"Products in the 80% Pareto core: {len(core):,} of {len(pareto):,}",
                    f"Core positive Net Revenue: {core_total:,.2f}",
                    f"Share of positive product Net Revenue: {core_share:.2f}%",
                ],
                "The Pareto core is calculated only across products with positive Net Revenue. This is a descriptive concentration view, not a universal performance threshold.",
                "Prioritize service-level and stock-availability reviews for core products while monitoring the remaining product range.",
                "Reuse Phase 4 product_analysis(...)[pareto]; denominator is positive product Net Revenue.",
            ))

    customers = customer_analysis(selected)
    customer_rows = customers["customers"]
    if customers["total_customers"] > 0 and not customer_rows.empty:
        repeated = int((customer_rows["Orders"] >= 2).sum())
        one_order = int((customer_rows["Orders"] == 1).sum())
        zero_order = int((customer_rows["Orders"] <= 0).sum())
        repeat_rate = float(customers["repeat_customer_rate"])
        insights.append(_insight(
            "Customer", "Observed repeat purchasing among valid customer IDs",
            [
                f"Valid customers: {customers['total_customers']:,}",
                f"Customers with at least 2 observed sale invoices: {repeated:,}",
                f"Customers with 1 observed sale invoice: {one_order:,}",
                f"Customers with no recorded sale invoice: {zero_order:,}",
                f"Repeat customer rate in this Processing ID/date window: {repeat_rate:.2f}%",
            ],
            "The measure describes invoice frequency within the observed dataset and date window. A customer with one observed invoice is not necessarily newly acquired; earlier history may be absent from the source.",
            "Use the observed repeat rate as a prompt to examine retention and purchase frequency; validate full customer history before designing acquisition or churn campaigns.",
            "Count distinct eligible NORMAL_SALE invoices per valid CustomerID; repeat means Orders >= 2.",
        ))
        top_customer = customer_rows.iloc[0]
        customer_share = top_customer.get("RevenueContribution")
        share_text = f"{float(customer_share):.2f}% of eligible filtered Net Revenue" if pd.notna(customer_share) else "Unavailable"
        insights.append(_insight(
            "Customer value", "Highest observed customer Net Revenue",
            [
                f"Customer Net Revenue: {float(top_customer['CustomerRevenue']):,.2f}",
                f"Observed sale invoices: {int(top_customer['Orders']):,}",
                f"Revenue contribution: {share_text}",
            ],
            "Customer attribution excludes missing, blank and Unknown CustomerID values. Unattributed eligible revenue remains in the contribution denominator.",
            "Review service quality and repeat purchase patterns for high-value accounts; avoid exposing customer identifiers in shared reports.",
            "Use the first row of customer_analysis(...)[customers], ranked by authoritative CustomerRevenue.",
        ))

    markets = geographic_analysis(selected)["top_markets"]
    if not markets.empty:
        top_market = markets.iloc[0]
        share = top_market.get("RevenueContribution")
        share_text = f"{float(share):.2f}%" if pd.notna(share) else "N/A"
        insights.append(_insight(
            "Geography", f"Top observed market: {str(top_market['Country'])}",
            [
                f"Net Revenue: {float(top_market['NetRevenue']):,.2f}",
                f"Orders: {int(top_market['Orders']):,}",
                f"Revenue contribution: {share_text}",
            ],
            "Only actual valid Country values are included. Missing or Unknown countries are not shown as a market but remain in the contribution denominator.",
            "Review demand, fulfilment and service capacity in this market before making a geographic expansion decision.",
            "Reuse geographic_analysis(...)[top_markets]; no location or coordinate is inferred.",
        ))

    order_metrics = order_analysis(selected)
    if order_metrics["total_orders"] > 0:
        aov = order_metrics["average_order_value"]
        average_items = order_metrics["average_items_per_order"]
        evidence = [
            f"Valid sale orders: {order_metrics['total_orders']:,}",
            f"Average Order Value: {float(aov):,.2f}" if aov is not None else "Average Order Value: N/A",
            f"Average items per order: {float(average_items):.2f}" if average_items is not None else "Average items per order: N/A",
        ]
        insights.append(_insight(
            "Orders", "Observed order value and basket size", evidence,
            "An order is a distinct nonblank invoice with at least one valid NORMAL_SALE. Confirmed returns reduce an order only when they share that InvoiceNo; return-only invoices are not additional sale orders.",
            "Review basket composition and product combinations to identify opportunities for relevant cross-sell or bundle experiments.",
            "Reuse Phase 4 order_analysis(...) definitions for Total Orders, Average Order Value and average items per order.",
        ))

    # Forecast data is deliberately excluded unless it matches the selected source.
    forecast_used = False
    if (
        forecast_source_matches
        and isinstance(forecast_result, dict)
        and forecast_result.get("evaluation_status") == "AVAILABLE"
    ):
        best_model = forecast_result.get("best_model")
        forecast_frame = forecast_result.get("selected_forecast")
        history = forecast_result.get("history")
        if (
            best_model in MODEL_LABELS
            and isinstance(forecast_frame, pd.DataFrame)
            and not forecast_frame.empty
            and "Forecast" in forecast_frame.columns
            and isinstance(history, pd.Series)
            and not history.empty
        ):
            values = pd.to_numeric(forecast_frame["Forecast"], errors="coerce")
            if values.notna().all() and np.isfinite(values.to_numpy(dtype=float)).all():
                forecast_average = float(values.mean())
                forecast_total = float(values.sum())
                recent_average = float(history.tail(min(3, len(history))).mean())
                change = (
                    (forecast_average - recent_average) / abs(recent_average) * 100.0
                    if recent_average != 0 else None
                )
                evidence = [
                    f"Validation-selected model: {MODEL_LABELS[best_model]}",
                    f"Forecast horizon: {len(values):,} months",
                    f"Total forecast Net Revenue: {forecast_total:,.2f}",
                    f"Average forecast per month: {forecast_average:,.2f}",
                    f"Recent observed average (last up to 3 complete months): {recent_average:,.2f}",
                    f"Average forecast vs recent average: {change:+.2f}%" if change is not None else "Percentage comparison unavailable because recent average is zero",
                ]
                insights.append(_insight(
                    "Forecast", "A source-matched revenue forecast is available", evidence,
                    "The estimate comes from the validation-selected model in the cached experiment for this exact Dataset and Processing ID. It is not a guaranteed business outcome.",
                    "Use the forecast as one planning scenario; review validation scores, source coverage and business changes before committing inventory or cash plans.",
                    "Include only when the caller confirms an exact Dataset/Processing ID match and the experiment has a validation-selected model.",
                ))
                forecast_used = True

    return {
        "source_start": source_start,
        "source_end": source_end,
        "selected_start": selected_start,
        "selected_end": selected_end,
        "summary": {
            "gross_revenue": gross,
            "return_value": returns,
            "net_revenue": net,
            "total_orders": int(kpis["total_orders"]),
            "total_customers": int(kpis["total_customers"] or 0),
            "average_order_value": kpis["average_order_value"],
            "total_quantity_sold": float(kpis["total_quantity_sold"]),
        },
        "insights": insights,
        "forecast_used": forecast_used,
    }
