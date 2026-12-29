# SalesInsight – Retail Sales Analytics & Forecasting Platform

This repository contains the SalesInsight Streamlit application developed in phases. The current implementation includes the Phase 2 UI foundation and **Phase 3 Data Management & ETL**.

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
python -m compileall -q app.py config.py src tests
python -m pytest -q
```

The tests use temporary storage and generated in-memory CSV/XLSX samples; no external sales data is included.

## Project screens

1. Overview Dashboard
2. Data Management (Phase 3)
3. Sales Analytics (UI shell; analytics is a later phase)
4. Revenue Forecasting (UI shell)
5. Model Evaluation (UI shell)
6. Business Insights (UI shell)
7. Reports & Export (UI shell)

**Phase boundary:** Phase 3 implements Data Management and ETL only. It does not implement the Phase 4 analytics module or any forecasting logic.


## Phase 3.1 – ETL audit and quality policy

- Validation categories: Data Errors, Business Warnings, and Informational Issues. Negative quantities are informational; they are not automatically classed as errors or verified returns.
- Duplicate invoice lines are detected with a business-key heuristic and are warnings, not automatic deletion instructions.
- Each ETL history record is a reproducibility snapshot. Historical runs never infer their mapping from the dataset's latest mapping.
- Local Mode checks the raw upload's SHA-256 on reads, writes per-run output to a unique folder, and refuses to overwrite an existing Processing ID.
- SQL Server writes the ETL run and processed records in one database transaction; unique keys and foreign keys protect processing and dataset integrity.
- SQL Server integration tests require `SQLSERVER_TEST_URL` and `pyodbc`. Without a reachable test database, these tests are deliberately skipped; code review is not evidence of a live SQL Server integration test.
