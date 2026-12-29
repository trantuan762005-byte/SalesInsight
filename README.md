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
- Negative quantities are retained and classified as `RETURN`; they are not automatically discarded.
- Negative unit prices are excluded by default and are reported as critical issues.
- Outliers are flagged (`IsOutlier`) and retained by default. Removal requires the user to explicitly select that policy.
- `LineAmount = Quantity × UnitPrice`, so return lines remain negative.
- Optional text NULL values can be retained or filled with `Unknown`.

The original uploaded bytes are never modified. Every ETL attempt records its processing ID, timestamps, input/output/dropped/warning counts, rules, and status.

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
