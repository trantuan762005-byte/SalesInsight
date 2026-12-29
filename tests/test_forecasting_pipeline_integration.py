from __future__ import annotations

from io import BytesIO

import pandas as pd

from src.data.cleaner import CleaningConfig
from src.services.analytics_service import AnalyticsService
from src.services.dataset_service import create_dataset
from src.services.etl_service import run_etl
from src.services.forecasting_service import (
    build_monthly_revenue_input,
    run_forecast_experiment,
)
from src.storage.local_storage import LocalStorage


def _synthetic_retail_csv() -> bytes:
    periods = pd.period_range("2021-01", periods=36, freq="M")
    rows = []
    for index, period in enumerate(periods):
        invoice = f"INV-{period.strftime('%Y%m')}"
        invoice_date = (
            period.start_time.date()
            if index == 0
            else period.end_time.date()
            if index == len(periods) - 1
            else (period.start_time + pd.Timedelta(days=12)).date()
        )
        rows.extend([
            {
                "InvoiceNo": invoice,
                "InvoiceDate": invoice_date.isoformat(),
                "Quantity": 2,
                "UnitPrice": 12.0 + index,
                "Product": "Widget",
                "StockCode": "W-01",
                "Category": "Gadgets",
                "CustomerID": "C-001",
                "Country": "VN",
            },
            {
                "InvoiceNo": invoice,
                "InvoiceDate": invoice_date.isoformat(),
                "Quantity": 1,
                "UnitPrice": 5.0,
                "Product": "Cable",
                "StockCode": "C-01",
                "Category": "Accessories",
                "CustomerID": "C-001",
                "Country": "VN",
            },
        ])

    # These rows exercise ETL classification without contributing to sales revenue.
    rows.extend([
        {
            "InvoiceNo": "C-CANCELLED",
            "InvoiceDate": "2022-01-01",
            "Quantity": 1,
            "UnitPrice": 10000.0,
            "Product": "Cancelled item",
            "StockCode": "X-01",
            "Category": "Other",
            "CustomerID": "C-002",
            "Country": "VN",
        },
        {
            "InvoiceNo": "INV-UNKNOWN-ADJUSTMENT",
            "InvoiceDate": "2022-06-15",
            "Quantity": -2,
            "UnitPrice": 30.0,
            "Product": "Adjustment",
            "StockCode": "ADJ-01",
            "Category": "Other",
            "CustomerID": None,
            "Country": "VN",
        },
        {
            "InvoiceNo": "INV-INVALID-DATE",
            "InvoiceDate": "not-a-date",
            "Quantity": 1,
            "UnitPrice": 9999.0,
            "Product": "Invalid date row",
            "StockCode": "BAD-01",
            "Category": "Other",
            "CustomerID": None,
            "Country": "VN",
        },
    ])
    frame = pd.DataFrame(rows)
    stream = BytesIO()
    frame.to_csv(stream, index=False)
    return stream.getvalue()


def test_synthetic_upload_etl_analytics_and_forecasting_pipeline(tmp_path):
    storage = LocalStorage(tmp_path / "salesinsight-storage")
    raw_bytes = _synthetic_retail_csv()

    dataset, uploaded = create_dataset(
        storage,
        name="Synthetic 36-month retail",
        filename="synthetic_retail.csv",
        raw_bytes=raw_bytes,
    )
    assert uploaded.frame.shape[0] == 75
    assert storage.read_raw_bytes(dataset["id"]) == raw_bytes

    etl_run = run_etl(storage, dataset["id"], CleaningConfig())
    assert etl_run["status"] == "SUCCEEDED"
    processing_id = etl_run["processing_id"]
    assert processing_id
    assert storage.read_raw_bytes(dataset["id"]) == raw_bytes

    stored_processed = storage.read_processed_frame(dataset["id"], processing_id)
    assert "C-CANCELLED" not in set(stored_processed["InvoiceNo"])
    assert "UNKNOWN_ADJUSTMENT" in set(stored_processed["LineType"])
    assert "INV-INVALID-DATE" not in set(stored_processed["InvoiceNo"])

    loaded = AnalyticsService(storage).load_processed_data(dataset["id"], processing_id)
    authoritative = loaded.frame.copy(deep=True)
    assert loaded.processing_run["processing_id"] == processing_id
    assert loaded.processing_run["status"] == "SUCCEEDED"

    forecast_input = build_monthly_revenue_input(loaded.frame)
    assert len(forecast_input.series) == 36
    assert forecast_input.excluded_partial_months == ()
    assert forecast_input.zero_filled_months == ()
    pd.testing.assert_frame_equal(loaded.frame, authoritative)

    experiment = run_forecast_experiment(
        forecast_input.series,
        horizon=3,
        models=["naive", "moving_average"],
        max_folds=3,
        min_validation_folds=3,
        moving_average_window=3,
    )
    assert experiment["evaluation_status"] == "AVAILABLE"
    assert experiment["best_model"] in {"naive", "moving_average"}
    assert experiment["selected_forecast"] is not None
    assert len(experiment["selected_forecast"]) == 3
    assert experiment["selected_forecast"]["Forecast"].notna().all()
    assert experiment["validation_predictions"]["TargetPeriod"].min() > (
        forecast_input.series.index[0].to_timestamp()
    )
    pd.testing.assert_frame_equal(loaded.frame, authoritative)
    assert storage.read_raw_bytes(dataset["id"]) == raw_bytes
    assert storage.read_processed_frame(dataset["id"], processing_id).equals(stored_processed)
