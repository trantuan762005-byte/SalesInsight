# SalesInsight – Phase 2: UI/UX & Application Foundation

SalesInsight is a Streamlit application foundation for a retail sales analytics and revenue forecasting platform. Phase 2 delivers the shared application shell, navigation, seven screen layouts, dataset context, persistent shared filter controls, reusable UI components, and explicit empty/loading/error-state support.

> **Scope boundary:** This is Phase 2 only. CSV/Excel ingestion, ETL, SQL Server integration, business calculations, forecasting model execution, model evaluation, insight generation, and report generation are not implemented here. The UI does not display fabricated KPI values or synthetic charts.

## Requirements

- Python 3.10 or newer
- macOS, Windows, or Linux

## Run on macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Run on Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Screens

1. Overview Dashboard
2. Data Management
3. Sales Analytics
4. Revenue Forecasting
5. Model Evaluation
6. Business Insights
7. Reports & Export

## Phase 2 implementation

- Light SaaS theme using navy and royal blue, with Inter font and responsive layout adjustments.
- Sidebar navigation driven by Streamlit session state.
- Active dataset context displayed in the page header and dataset selector in the sidebar.
- Shared date/category/product/region filter controls across analytical pages. Values persist across page navigation.
- Reusable UI components for metric cards, empty states, feature cards, page feedback, loading states, and error states.
- Page-level error boundary so a rendering failure does not take down the entire navigation shell.
- Dataset state is session based in Phase 2; persistent database storage is not enabled yet.

## Validation

```bash
python -m pytest -q
python -m compileall -q app.py config.py src tests
```

## Security and configuration

`.env.example` is a template only. Never commit a real `.env` file, database password, API key, or user data. SQL Server configuration will be completed in the database integration phase.
