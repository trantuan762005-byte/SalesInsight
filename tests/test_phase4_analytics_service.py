from __future__ import annotations

import pandas as pd
import pytest

from src.services.analytics_service import (
    AnalyticsDataError,
    AnalyticsService,
    dimension_performance,
    executive_kpis,
    prepare_analytics_frame,
    revenue_trend,
)


class FakeStorage:
    def __init__(self, frame):
        self.frame = frame.copy(deep=True)
        self.raw_reads = 0
        self.processing_reads = []
        self.datasets = [{"id": "dataset-1", "name": "Retail demo"}]
        self.runs = [
            {"dataset_id": "dataset-1", "processing_id": "success-1", "status": "SUCCEEDED"},
            {"dataset_id": "dataset-1", "processing_id": "failed-1", "status": "FAILED"},
        ]

    def list_datasets(self):
        return self.datasets

    def list_etl_runs(self, dataset_id):
        return [run for run in self.runs if run["dataset_id"] == dataset_id]

    def read_processed_frame(self, dataset_id, processing_id):
        self.processing_reads.append(processing_id)
        return self.frame.copy(deep=True)

    def read_raw_bytes(self, dataset_id):
        self.raw_reads += 1
        raise AssertionError("Analytics must never read Raw Data")


def sample_frame():
    return pd.DataFrame({
        "InvoiceNo": ["A100", "A101", "R200", "U300", "C400"],
        "InvoiceDate": ["2025-01-01", "2025-01-02", "2025-01-15", "2025-02-02", "2025-02-03"],
        "Quantity": [2, 1, -1, -2, 1],
        "UnitPrice": [10, 20, 10, 5, 8],
        "Product": ["Pen", "Book", "Pen", "Unknown adjustment", "Bag"],
        "StockCode": ["P1", "B1", "P1", "U1", "B2"],
        "Category": ["Stationery", "Stationery", "Stationery", "Other", "Accessories"],
        "CustomerID": ["C01", "C02", "C01", None, "C03"],
        "Country": ["UK", "UK", "UK", "FR", "FR"],
        "IsCancelled": [False, False, False, False, True],
        "LineType": ["NORMAL_SALE", "NORMAL_SALE", "RETURN_TRANSACTION", "UNKNOWN_ADJUSTMENT", "CANCELLED_TRANSACTION"],
        "LineAmount": [20, 20, -10, -10, 8],
        "GrossRevenue": [20, 20, 0, 0, 0],
        "ReturnValue": [0, 0, 10, 0, 0],
        "ReturnValueStatus": ["NOT_A_RETURN", "NOT_A_RETURN", "CALCULATED_FROM_EXPLICIT_MARKER", "NOT_A_RETURN", "NOT_A_RETURN"],
        "NetRevenue": [20, 20, -10, 0, 0],
    })


def test_loads_only_the_exact_successful_processing_id_and_never_reads_raw():
    storage = FakeStorage(sample_frame())
    loaded = AnalyticsService(storage).load_processed_data("dataset-1", "success-1")
    assert loaded.processing_run["processing_id"] == "success-1"
    assert storage.processing_reads == ["success-1"]
    assert storage.raw_reads == 0
    assert loaded.frame is not storage.frame


def test_failed_or_unknown_processing_id_is_rejected_before_read():
    storage = FakeStorage(sample_frame())
    service = AnalyticsService(storage)
    with pytest.raises(AnalyticsDataError, match="ETL chưa SUCCEEDED"):
        service.load_processed_data("dataset-1", "failed-1")
    with pytest.raises(AnalyticsDataError, match="ETL chưa SUCCEEDED"):
        service.load_processed_data("dataset-1", "missing")
    assert storage.processing_reads == []


def test_successful_run_list_excludes_failed_runs():
    runs = AnalyticsService(FakeStorage(sample_frame())).list_successful_runs("dataset-1")
    assert [run["processing_id"] for run in runs] == ["success-1"]


def test_unknown_dataset_is_rejected():
    service = AnalyticsService(FakeStorage(sample_frame()))
    with pytest.raises(AnalyticsDataError, match="Không tìm thấy dataset"):
        service.load_processed_data("unknown", "success-1")


def test_missing_core_columns_fail_but_missing_optional_columns_warn():
    incomplete = pd.DataFrame({"InvoiceNo": ["A1"], "InvoiceDate": ["2025-01-01"]})
    with pytest.raises(AnalyticsDataError, match="Quantity, UnitPrice"):
        prepare_analytics_frame(incomplete)

    minimal = pd.DataFrame({
        "InvoiceNo": ["A1"], "InvoiceDate": ["2025-01-01"],
        "Quantity": [2], "UnitPrice": [5],
    })
    original = minimal.copy(deep=True)
    frame, warnings = prepare_analytics_frame(minimal)
    assert frame.loc[0, "GrossRevenue"] == 10
    assert frame.loc[0, "NetRevenue"] == 10
    assert any("Thiếu cột tùy chọn" in item for item in warnings)
    pd.testing.assert_frame_equal(minimal, original)


def test_negative_quantity_alone_is_not_a_confirmed_return():
    frame, warnings = prepare_analytics_frame(pd.DataFrame({
        "InvoiceNo": ["A1", "A2"],
        "InvoiceDate": ["2025-01-01", "2025-01-02"],
        "Quantity": [1, -1],
        "UnitPrice": [10, 10],
    }))
    assert frame.loc[1, "LineType"] == "UNKNOWN_ADJUSTMENT"
    assert frame["ReturnValue"].sum() == 0
    assert any("UNKNOWN_ADJUSTMENT" in item for item in warnings)


def test_executive_kpis_follow_phase3_revenue_classification():
    frame, _ = prepare_analytics_frame(sample_frame())
    metrics = executive_kpis(frame)
    assert metrics["gross_revenue"] == pytest.approx(40)
    assert metrics["return_value"] == pytest.approx(10)
    assert metrics["net_revenue"] == pytest.approx(30)
    assert metrics["total_orders"] == 2
    assert metrics["total_quantity_sold"] == pytest.approx(3)
    assert metrics["total_customers"] == 2
    # Return-only invoice R200 reduces Net Revenue but is not a sale order.
    # AOV is the mean of invoice-level order revenue (A100 and A101).
    assert metrics["average_order_value"] == pytest.approx(20)


def test_revenue_trend_fills_missing_periods_and_supports_month_and_quarter():
    frame, _ = prepare_analytics_frame(sample_frame())
    monthly = revenue_trend(frame, "Monthly")
    quarterly = revenue_trend(frame, "Quarterly")
    assert len(monthly) == 2
    assert monthly["NetRevenue"].tolist() == pytest.approx([30, 0])
    assert len(quarterly) == 1
    assert quarterly.loc[0, "NetRevenue"] == pytest.approx(30)


def test_product_performance_includes_explicit_returns_but_not_cancelled_orders():
    frame, _ = prepare_analytics_frame(sample_frame())
    products = dimension_performance(frame, "Product", 10)
    assert set(products["Product"]) == {"Pen", "Book"}
    assert products["RevenueContribution"].sum() == pytest.approx(100)


def test_unavailable_dimension_returns_empty_frame():
    frame, _ = prepare_analytics_frame(sample_frame())
    assert dimension_performance(frame, "MissingDimension").empty


def test_local_storage_end_to_end_reads_processed_run_by_processing_id(tmp_path):
    from src.services.dataset_service import create_dataset
    from src.services.etl_service import run_etl
    from src.storage.local_storage import LocalStorage

    raw = (
        "InvoiceNo,InvoiceDate,Quantity,UnitPrice,Product,CustomerID,Country\n"
        "A1,2025-01-01,2,10,Pen,C1,UK\n"
        "A2,2025-01-02,1,20,Book,C2,UK\n"
    ).encode("utf-8")
    storage = LocalStorage(tmp_path / "analytics-store")
    metadata, _ = create_dataset(
        storage, name="Analytics integration", filename="sales.csv", raw_bytes=raw
    )
    run = run_etl(storage, metadata["id"])
    assert run["status"] == "SUCCEEDED"
    loaded = AnalyticsService(storage).load_processed_data(metadata["id"], run["processing_id"])
    assert loaded.frame["GrossRevenue"].sum() == pytest.approx(40)
    assert loaded.processing_run["processing_id"] == run["processing_id"]
