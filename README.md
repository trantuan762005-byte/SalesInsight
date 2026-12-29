# SalesInsight – UI Foundation (Phase 2)

SalesInsight is a Streamlit application for retail sales analytics and revenue forecasting. This delivery implements the Phase 2 interface foundation: branding, navigation, seven page shells, shared UI components, and dataset-aware empty states.

> **Important:** This is the UI foundation, not the complete application. CSV/Excel ingestion, ETL, SQL Server persistence, analytics calculations, forecasting models, model evaluation, insights generation, and report exports are implemented in later phases. The interface intentionally does not show fabricated KPIs or forecast values.

## Requirements

- Python 3.10 or newer
- macOS, Windows, or Linux

## Setup on macOS

```bash
cd SalesInsight
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Setup on Windows

```powershell
cd SalesInsight
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Screens

1. Overview
2. Data Management
3. Sales Analytics
4. Revenue Forecasting
5. Model Evaluation
6. Business Insights
7. Reports & Export

## Scope

Implemented now: Streamlit entry point, shared theme, sidebar navigation, seven screens, page headers, dataset status, clear empty states, and styling.

Next: CSV/Excel import, column mapping, validation, cleaning, transformation, data-quality report, and SQL Server repository layer.

## Secrets

`.env.example` documents planned SQL Server configuration. Do not commit real `.env` files or credentials.
