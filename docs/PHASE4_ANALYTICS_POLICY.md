# SalesInsight – Phase 4.1 Analytics Policy

This document defines the authoritative business rules used by Sales Analytics. It is descriptive and diagnostic only; forecasting and machine learning are out of scope.

## 1. Source-of-truth and immutability

- Analytics reads only Processed Data from an ETL run whose status is SUCCEEDED.
- A dataset and exact Processing ID are required. Raw Data is never used as an analytics fallback.
- Analytics normalizes a deep in-memory copy. It does not update ETL output, dataset metadata, or ETL history.
- Every dimension and date filter is applied to the same selected Processed Data frame before KPI and chart calculations.
- When optional dimensions are absent, unrelated analytics remain available and the UI explains which analyses are unavailable.

## 2. Monetary sign convention and financial definitions

Amounts retain the currency and unit in the source dataset. SalesInsight does not perform foreign-exchange conversion.

| Measure | Definition |
|---|---|
| Gross Revenue | Sum of non-negative LineAmount from valid, dated, positive-quantity NORMAL_SALE rows only. |
| Return Value | Positive deduction from rows classified RETURN_TRANSACTION whose ReturnValueStatus is CALCULATED_FROM_EXPLICIT_MARKER. |
| Net Revenue | Gross Revenue - Return Value. Always recomputed by Analytics. |

The source GrossRevenue, ReturnValue and NetRevenue columns are not blindly trusted as authoritative. Analytics derives measures from transaction classification and line amount. Source Net Revenue is preserved as StoredNetRevenue; the row-level difference and NetRevenueInconsistent flag are also preserved for UI review and export. When a mismatch is found, a data-quality warning includes the mismatch count and example invoice numbers.

ReturnValue is stored as a positive magnitude and subtracted from Gross Revenue. A negative source Return Value on an explicitly calculated return is normalized to its absolute value and flagged. Analytics does not infer Return Value from negative Quantity or negative Line Amount.

The following never contributes to Gross Revenue or Return Value:
- CANCELLED_TRANSACTION
- UNKNOWN_ADJUSTMENT
- Invalid/missing date or invalid/missing quantity, unit price or line amount.

A negative quantity alone is not proof of a return. A return requires Phase 3's explicit RETURN_TRANSACTION classification and explicit calculated-return status.

## 3. Revenue comparison policy

The comparison output reports Gross Revenue, Return Value and Net Revenue for both the selected and previous periods. Revenue Analysis shows a grouped comparison chart and a cumulative Net Revenue series that restarts at the selected date window.

- A selection spanning exactly one complete calendar month compares with the immediately preceding complete calendar month. Any other custom range compares with the immediately preceding range of the same number of calendar days.
- Growth is (current revenue - previous revenue) / abs(previous revenue) × 100.
- A zero or invalid previous-period baseline produces N/A (growth_status=ZERO_BASELINE or INVALID_BASELINE), not 0%.
- Growth is also unavailable when Processed Data's date coverage does not span the complete current and comparison periods (INCOMPLETE_DATA_COVERAGE). This is intentionally conservative; the UI shows the source date coverage.
- For MoM and YoY table rows whose current calendar month is partial, the rate is unavailable (PARTIAL_PERIOD) rather than comparing a partial month with a full month. It is also unavailable if the source date coverage does not span both full calendar months. A full-calendar-month date mode is available when the user needs full-month values.
- Negative baselines use their absolute magnitude as denominator; values are finite and are never displayed as infinity.
- Monthly MoM uses the immediately preceding calendar month. YoY uses the same calendar month one year earlier. Growth is unavailable when the relevant baseline is zero or absent.
- The comparison uses the same non-date dimensions (product, category, country, customer and transaction type) as the visible selection. The previous-period records are loaded from the same selected ETL Processing ID.

## 4. Date window and partial periods

The user selects one of two date interpretations:

1. Selected date range – exact selected start and end dates apply to every KPI, chart, ranking, dimension and export.
2. Full calendar months – the start expands to day 1 of its month and the end expands to the last day of its month. The expanded range applies consistently to every module.

Time-series aggregates include PartialPeriod so periods cut by a selected date boundary are identifiable. The monthly chart and monthly CSV summary use the same effective date window. Growth context is computed from the same dimension filters but retains prior dates needed for comparison.

## 5. Product and category metrics

- Product uses Product when it contains usable values; otherwise it falls back to StockCode.
- Top 10 lists are provided for Net Revenue, Gross Revenue and Quantity Sold. Bottom 10 is ranked by Net Revenue.
- Product order count is the number of distinct nonblank invoices containing a valid NORMAL_SALE for that product. Return lines do not create orders.
- Revenue Contribution denominator is total eligible Net Revenue in the entire current filtered frame, before Top-N truncation. It is not the Top-N sum.
- Category analysis is shown only when usable Category values exist.
- Pareto uses positive product Net Revenue as its denominator, sorts products by Net Revenue descending, and marks the set of products whose cumulative positive-revenue contribution reaches the 80% threshold.

## 6. Customer metrics

A valid customer is a non-null, nonblank CustomerID other than Unknown (case-insensitive). Invalid IDs are not grouped as customers.

- Customer Revenue is Net Revenue attributed to that valid CustomerID from eligible normal sales and explicitly calculated confirmed returns.
- Total Orders is the number of distinct eligible sale invoices in the filtered frame, including invoices whose CustomerID is missing or unknown. Customer-attributed orders are counted separately for customer-level frequency and repeat calculations.
- Customer Orders are distinct nonblank invoices containing at least one valid NORMAL_SALE attributed to a valid CustomerID.
- Average Spending is total valid-customer revenue divided by eligible unique customers.
- Purchase Frequency is eligible distinct invoices per valid customer.
- Repeat Customer Rate is customers with at least two distinct eligible invoices divided by eligible unique customers.
- Customer Revenue Contribution uses total eligible Net Revenue of the current filtered frame as denominator. Revenue attached to missing/unknown customers remains in that denominator but is not assigned to a named customer.

Return-only invoices do not create orders. Confirmed returns on a sale invoice reduce that customer's revenue.

## 7. Geographic metrics

Country analysis uses actual non-null, nonblank, non-Unknown country values only. It reports Gross Revenue, Return Value, Net Revenue, distinct sale invoices, Quantity Sold and Revenue Contribution. Contribution denominator is the total eligible Net Revenue of the current filtered frame; transactions with missing country remain in the denominator but are not displayed as a named market.

The UI uses bar charts and a treemap. It does not invent latitude/longitude or map missing geographic data.

## 8. Order metrics

- An order is a distinct, nonblank InvoiceNo containing at least one valid NORMAL_SALE.
- Cancelled-only invoices, unknown-adjustment-only invoices and return-only invoices are not additional orders.
- Order Gross Revenue is the sum of valid NORMAL_SALE lines in that invoice.
- Confirmed Return Value for the same invoice is deducted from that order's value.
- Average Order Value is the mean of eligible invoice-level Order Revenue. Confirmed returns reduce the order only when recorded under the same InvoiceNo; a separate return-only invoice affects overall Net Revenue but is not allocated to another sale invoice or counted as a new order. Executive Overview uses the same calculation as Order Analysis.
- Average Items per Order is total positive sold quantity divided by eligible unique invoices.
- Order frequency is counted by the first valid sale date in each invoice.

## 9. Shared filters and exports

Dataset and Processing ID identify the source. Date range, product, category, country, customer and transaction type then define one shared filtered frame. Executive KPIs, Revenue Analysis, Product Analysis, Customer Analysis, Geographic Analysis, Order Analysis and CSV exports use that same filtered frame. A reset action restores all dimensions and the full available date range.

CSV downloads use UTF-8-SIG. Available exports are filtered transaction records, monthly revenue summary, product ranking, customer ranking and country ranking. Ranking exports are calculated from the current filtered frame, not from an unfiltered dataset.
