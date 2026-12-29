# SalesInsight – Retail Sales Analytics & Forecasting Platform

This repository contains the SalesInsight Streamlit application developed in phases. The Phase 4.1 branch includes the Phase 2 UI foundation, Phase 3 Data Management & ETL, and Phase 4 business analytics. The Phase 5 forecasting engine is delivered on feature/phase5-forecasting-engine. The Forecasting and Model Evaluation pages are integrated on feature/phase5-forecasting-dashboard.

## Phase 3 scope

- CSV, XLSX, XLS upload (XLS uses `xlrd`); Excel worksheet selection.
- CSV encoding and delimiter detection with manual overrides.
- File preview, file size, rows/columns, and configurable dataset name.
- Independent datasets with suggested and editable source-to-standard column mappings.
- Required-column checks (`InvoiceNo`, `InvoiceDate`, `Quantity`, `UnitPrice`).
- Data quality report with severity, affected row count, percentage, sample records, and resolution guidance.
- Cleaning preview and configurable ETL rules.
- Immutable raw upload, processed output, dataset metadata, and ETL history.
- Local filesystem mode by default; optional SQL Server persistence adapter.

## Requirements

- Python 3.10 or newer.
- Microsoft Excel readers: `openpyxl` for XLSX and `xlrd` for XLS.
- `statsmodels` provides Simple Exponential Smoothing, Holt, Holt-Winters, ARIMA, and SARIMA models.
- SQL Server mode additionally requires Microsoft ODBC Driver 18 and `pyodbc`.

## Run in Local Mode (default)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

Open the URL printed by Streamlit, usually `http://localhost:8501`.

Local data is stored under `data/storage/`:

```text
data/storage/
└── datasets/
    └── <dataset-id>/
        ├── metadata.json
        ├── raw/<original-file>
        └── etl/<processing-id>/
            ├── run.json
            └── processed.json
```

`data/storage/` is excluded from Git because it can contain private sales data. The raw file is stored byte-for-byte and ETL operates on a newly loaded DataFrame copy.

## Configure SQL Server Mode

1. Install Microsoft SQL Server and Microsoft ODBC Driver 18 for SQL Server.
2. Install optional Python connector requirements:

   ```bash
   pip install -r requirements-sqlserver.txt
   ```

3. Set `.env`:

   ```dotenv
   STORAGE_MODE=sqlserver
   SQLSERVER_URL=mssql+pyodbc://USER:PASSWORD@SERVER/SalesInsight?driver=ODBC+Driver+18+for+SQL+Server&TrustServerCertificate=yes
   ```

   For Windows Integrated Authentication, use an appropriate SQLAlchemy `mssql+pyodbc` URL with `Trusted_Connection=yes`.
4. Start the app. The adapter creates the `SI_Datasets`, `SI_RawFiles`, `SI_ETLRuns`, and `SI_ProcessedRecords` tables if they do not exist.

Never commit `.env`, passwords, uploaded source files, or processed business data.

## ETL rules

- Exact duplicate rows are removed from the processed copy only.
- Missing required fields can be dropped according to the cleaning configuration.
- Invalid dates and non-numeric required values are excluded by default.
- Invoice numbers beginning with C are treated as cancelled invoices and excluded by default (a configurable retail convention, not a universal rule).
- Cancelled invoices are detected using configurable invoice prefixes (default `C`). `remove_cancelled_invoices=True` excludes them; when false they are retained with `IsCancelled=True` and `LineType=CANCELLED_TRANSACTION`.
- Negative quantities alone are **not** proof of a return. Negative lines without an explicit trusted return marker are classified as `UNKNOWN_ADJUSTMENT`; explicit return markers can produce `RETURN_TRANSACTION`.
- Normal positive sales are `NORMAL_SALE`. Revenue fields are present, but `ReturnValue` defaults to `not_calculated`; it is only calculated when the user explicitly enables the trusted return-marker policy.
- `LineAmount = Quantity × UnitPrice`. `GrossRevenue` includes normal sales; `NetRevenue = GrossRevenue - ReturnValue`. Unknown adjustments and cancelled transactions do not contribute to Gross Revenue.
- Date parsing explicitly records day-first or month-first. Textual dates such as `01/02/2025` are flagged as ambiguous; users can either parse using the selected preference and retain a warning or reject ambiguous values.
- Negative unit prices are excluded by default and are reported as critical data errors.
- Outliers are flagged (`IsOutlier`) and retained by default. Removal requires the user to explicitly select that policy.
- Optional text NULL values can be retained or filled with `Unknown`.

The original uploaded bytes are never modified. Each ETL run stores its own raw SHA-256, column mapping, sheet/CSV parsing settings, date parsing configuration, cleaning configuration, timestamps, row counts, and status. A failed run is stored separately and cannot overwrite a successful run. Local storage rejects duplicate Processing IDs and supports retrieval by Processing ID.

## Test and static validation

```bash
python -m pip check
python -m compileall -q app.py config.py src tests
python -m pytest -q
```

The tests use temporary storage and generated in-memory CSV/XLSX samples; no external sales data is included.

## Project screens

1. Overview Dashboard
2. Data Management (Phase 3 ETL)
3. Sales Analytics (Phase 4 descriptive, diagnostic and business performance analytics)
4. Revenue Forecasting (Phase 5 engine and Streamlit dashboard)
5. Model Evaluation (walk-forward validation and model comparison)
6. Business Insights (Phase 6 rule-based insight module)
7. Reports & Export (Phase 4 CSV exports within Sales Analytics; broader reporting remains future work)

**Phase boundary:** Phase 4 includes descriptive, diagnostic and business performance analytics only. Forecasting, machine learning and model evaluation are not implemented in this phase.


## Phase 3.1 – ETL audit and quality policy

- Validation categories: Data Errors, Business Warnings, and Informational Issues. Negative quantities are informational; they are not automatically classed as errors or verified returns.
- Duplicate invoice lines are detected with a business-key heuristic and are warnings, not automatic deletion instructions.
- Each ETL history record is a reproducibility snapshot. Historical runs never infer their mapping from the dataset's latest mapping.
- Local Mode checks the raw upload's SHA-256 on reads, writes per-run output to a unique folder, and refuses to overwrite an existing Processing ID.
- SQL Server writes the ETL run and processed records in one database transaction; unique keys and foreign keys protect processing and dataset integrity.
- SQL Server integration tests require `SQLSERVER_TEST_URL` and `pyodbc`. Without a reachable test database, these tests are deliberately skipped; code review is not evidence of a live SQL Server integration test.


## Phase 4.1 – Analytics correctness and business definitions

The complete sign convention, growth comparison policy, date-window interpretation, product/customer/geographic/order metric definitions, shared-filter semantics and CSV export scope are documented in [docs/PHASE4_ANALYTICS_POLICY.md](docs/PHASE4_ANALYTICS_POLICY.md).

- Gross Revenue is derived only from valid NORMAL_SALE rows. Return Value is a positive deduction and is recognized only when Phase 3 explicitly marks a confirmed return value as calculated. Net Revenue is always recomputed as Gross Revenue minus Return Value.
- Source Net Revenue is retained as audit evidence with its difference and inconsistency flag; it is never used as the authoritative figure when inconsistent.
- Full calendar-month comparisons use the previous full month. Other custom ranges compare with the immediately preceding equal-length period. Zero baselines are shown as unavailable, not 0%.
- All analysis modules and exports consume one shared date/dimension-filtered view. Users can choose exact selected dates or expand to full calendar months.
- Revenue contribution uses the entire eligible Net Revenue in the current filtered frame before Top-N truncation. Customer and country contributions keep unattributed revenue in the denominator, without grouping missing IDs as real entities.
- Orders are distinct nonblank InvoiceNo values containing at least one valid NORMAL_SALE. Cancelled-only, adjustment-only and return-only invoices are not additional orders. Confirmed return values reduce the matching order value.
- CSV downloads use UTF-8-SIG and reflect only the current filtered dataset and Processing ID.

## Phase 5 – Forecasting engine (engine milestone)

The Phase 5 engine milestone adds an independent monthly revenue forecasting service in src/services/forecasting_service.py. The Forecasting and Model Evaluation pages are connected to this service in the companion Phase 5 dashboard milestone.

Supported methods:
- Naive: repeats the latest observed monthly value.
- Moving Average: repeats the mean of the configured trailing window (default 3 months).
- Simple Exponential Smoothing (SES).
- Holt additive linear trend.
- Holt-Winters additive trend and 12-month seasonality.
- ARIMA(1,1,1).
- SARIMA(1,1,1) × (0,0,1,12).

Model requirements and validation are explicit. Final-fit minimum history is 2 months for Naive, 3 for Moving Average/SES, 4 for Holt, 8 for ARIMA, 24 for Holt-Winters, and 36 for SARIMA. Walk-forward comparison requires at least three one-step-ahead folds and uses identical target months for eligible models. The expanding training window never includes the month being predicted.

Model selection uses the lowest WAPE where defined, with MAE as a fallback when WAPE is undefined. MAPE excludes zero-valued actual months; WAPE is unavailable when the sum of absolute actual revenue is zero. ARIMA and SARIMA expose statsmodels prediction intervals; smoothing and baseline models do not claim unsupported confidence intervals.

The analytics adapter consumes _NetRevenueForAnalytics from the already prepared Phase 4 Analytics frame. It does not read Raw Data or the unverified source NetRevenue column. Incomplete first/last calendar months are excluded by default when the observed date coverage does not span the whole month. Months with no rows inside the observed coverage are zero-filled and reported as an assumption: an absent month is treated as no recorded sales, not proof of source completeness.

See docs/PHASE5_FORECASTING_METHODOLOGY.md for model definitions, minimum history, metric formulas, selection policy, and limitations.

## Phase 5 – Forecasting dashboard integration

The Forecasting and Model Evaluation pages load only a selected Dataset and a successful ETL Processing ID through the existing AnalyticsService. Both pages use the same source selector and the authoritative Phase 4 `_NetRevenueForAnalytics` field. They do not read Raw Data and do not apply the Sales Analytics date/dimension filters to the forecast history.

The Forecasting page shows complete monthly history, source date coverage, incomplete boundary months excluded from the series, and months zero-filled within the observed date coverage. Users configure the forecast horizon (1–36 months, default 3), model set, Moving Average window, and maximum validation folds. The page runs the engine only after an explicit action, displays the validation-selected model separately from any model chosen for visual inspection, and exports the displayed forecast to UTF-8-SIG CSV.

The Model Evaluation page displays the comparison and walk-forward predictions from the latest experiment for the same Dataset and Processing ID. If no matching experiment exists, it asks the user to run one on the Forecasting page. It does not reuse an experiment from another ETL run.

Streamlit AppTest coverage exercises the empty states and navigation for the two pages. A synthetic LocalStorage integration test also performs CSV ingestion, ETL, exact Processing ID loading through AnalyticsService, and a monthly forecast experiment while checking Raw Data and the prepared Analytics frame remain unchanged. These tests do not simulate file selection or mapping controls in a real browser. Browser E2E remains a separate acceptance activity.


## Phase 6 – Business Insights

The Business Insights page generates deterministic, rule-based observations from one selected successful ETL Processing ID. It reuses Phase 4 Analytics outputs for complete-month revenue comparisons, confirmed returns, product contribution and Pareto, observed customer purchase frequency, actual country values, and invoice-level order measures.

Each insight presents its evidence, interpretation, suggested action and calculation rule. Revenue movement is shown only when source coverage spans the current and previous full calendar months. Customer purchase frequency describes observed invoice history; one observed invoice is not labelled a new customer. Forecast-linked insight is included only when the cached experiment matches the exact selected Dataset and Processing ID and evaluation_status is AVAILABLE and a validation-selected model exists.

See [docs/PHASE6_BUSINESS_INSIGHTS_METHOD.md](docs/PHASE6_BUSINESS_INSIGHTS_METHOD.md) for the full rules, evidence and limitations.
