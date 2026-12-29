# Phase 6 – Business Insights Methodology

## Scope and source contract

Business Insights produces deterministic, rule-based observations from the prepared Phase 4 Analytics frame loaded for one exact successful ETL Processing ID. It does not read Raw Data, alter Processed Data, or independently recalculate financial measures.

Every insight includes observed evidence, a plain-language interpretation, a suggested review action, and the rule used. Recommendations are prompts for human review, not causal conclusions.

## Financial and period rules

- Gross Revenue, confirmed Return Value and Net Revenue are inherited from Phase 4 Analytics. Net Revenue is Gross Revenue minus confirmed Return Value.
- Revenue movement compares the latest fully covered calendar month in the selected Processing ID with the immediately preceding full month. It is shown only when source date coverage spans both months and the previous baseline is valid.
- Growth uses the Phase 4 formula: (current − previous) / abs(previous) × 100. Zero baselines and incomplete source coverage do not produce a percentage comparison.
- Return share is Return Value / Gross Revenue only when Gross Revenue is positive. Return Value includes only rows with the explicit Phase 3 calculated-return status.

## Product insights

- The leading product is ranked by authoritative Net Revenue. Product is used when available; Analytics falls back to StockCode when product names are not usable.
- Contribution is the Phase 4 full eligible filtered Net Revenue denominator, not the Top-N total.
- Pareto core is reused from Phase 4 product analysis and calculated only across products with positive Net Revenue. It is a descriptive concentration observation, not an assertion that an 80% concentration is inherently good or bad.

## Customer insights

- Customer analysis excludes null, blank and Unknown IDs.
- Repeat behaviour means at least two distinct eligible sale invoices for a valid CustomerID in the observed Processing ID/date window.
- A customer with one observed invoice is not labelled a newly acquired customer. Customers with zero attributed sale invoices are also reported separately. Earlier purchase history may be outside the source extract.
- Customer contribution keeps unattributed eligible revenue in the denominator. Narrative insights do not print raw CustomerID values.

## Geographic and order insights

- Country values come only from valid source Country entries. No location or coordinate is inferred.
- Orders are distinct nonblank invoices containing at least one valid NORMAL_SALE. Confirmed returns reduce an order only when recorded under the same InvoiceNo. Return-only invoices do not add orders.
- Average Order Value and average items per order reuse Phase 4 order-analysis outputs.

## Forecast-linked insight

A forecast observation is included only when the cached experiment belongs to the exact same Dataset and successful Processing ID selected in Business Insights, and the forecasting engine reports evaluation_status=AVAILABLE, has a validation-selected model, and contains a selected forecast. A stale experiment from another source is excluded.

A forecast is a model estimate, not a guaranteed outcome. The suggested action asks the user to consider validation performance, data coverage and business changes before planning.

## Limitations

- Rules are descriptive and do not establish causation.
- Customer cohorts and acquisition dates cannot be inferred from one aggregate invoice history.
- No arbitrary thresholds are used to label a metric as high/low risk.
- No external market data, geographic coordinates, margin, inventory, promotion or customer attributes are inferred.
- Missing optional dimensions degrade gracefully; unrelated insights remain available.
