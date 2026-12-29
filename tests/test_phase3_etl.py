from __future__ import annotations

import io

import pandas as pd
import pytest

from src.data.cleaner import CleaningConfig, clean_and_transform
from src.data.exceptions import ColumnMappingError, DataIngestionError
from src.data.loader import detect_delimiter, detect_encoding, load_uploaded_file
from src.data.mapping import REQUIRED_FIELDS, apply_column_mapping, suggest_column_mapping, validate_column_mapping
from src.data.validation import validate_dataframe
from src.services.dataset_service import create_dataset
from src.services.etl_service import run_etl
from src.storage.local_storage import LocalStorage


def retail_csv_bytes() -> bytes:
    text = """Invoice,Order Date,Qty,Price,SKU,Country
1001,01/02/2025,2,10,A1,UK
1001,01/02/2025,2,10,A1,UK
C1002,02/02/2025,1,12,A2,UK
1003,03/02/2025,-1,15,A3,UK
1004,not-a-date,1,11,A4,UK
1005,05/02/2025,unknown,9,A5,UK
1006,06/02/2025,1,-3,A6,UK
1007,07/02/2025,3,20,A7,UK
"""
    return text.encode("utf-8-sig")


def test_csv_upload_detects_encoding_and_delimiter():
    raw = "InvoiceNo;InvoiceDate;Quantity;UnitPrice\n1;01/01/2025;2;5\n".encode("cp1252")
    encoding = detect_encoding(raw)
    decoded = raw.decode(encoding)
    assert detect_delimiter(decoded) == ";"
    loaded = load_uploaded_file("sales.csv", raw)
    assert loaded.frame.shape == (1, 4)
    assert loaded.delimiter == ";"


def test_xlsx_upload_and_sheet_selection():
    from openpyxl import Workbook
    workbook = Workbook()
    first = workbook.active
    first.title = "Summary"
    first.append(["InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"])
    first.append(["A1", "2025-01-01", 1, 10])
    second = workbook.create_sheet("Transactions")
    second.append(["InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"])
    second.append(["A2", "2025-01-02", 2, 20])
    stream = io.BytesIO()
    workbook.save(stream)
    loaded = load_uploaded_file("sales.xlsx", stream.getvalue(), sheet_name="Transactions")
    assert loaded.sheet_names == ["Summary", "Transactions"]
    assert loaded.frame.iloc[0]["InvoiceNo"] == "A2"


def test_invalid_extension_and_empty_file_are_rejected():
    with pytest.raises(DataIngestionError):
        load_uploaded_file("sales.json", b"{}")
    with pytest.raises(DataIngestionError):
        load_uploaded_file("empty.csv", b"")


def test_column_mapping_suggests_aliases_and_checks_required_fields():
    columns = ["Invoice", "Order Date", "Qty", "Price", "SKU"]
    mapping = suggest_column_mapping(columns)
    assert mapping["InvoiceNo"] == "Invoice"
    assert mapping["InvoiceDate"] == "Order Date"
    assert mapping["Quantity"] == "Qty"
    assert mapping["UnitPrice"] == "Price"
    assert validate_column_mapping(mapping, columns)[0] is True
    mapping["UnitPrice"] = None
    valid, missing, _ = validate_column_mapping(mapping, columns)
    assert not valid and "UnitPrice" in missing


def test_quality_report_identifies_required_issues_returns_invoice_and_outliers():
    frame = pd.DataFrame({
        "InvoiceNo": ["A", "A", None, "D", "E", "F"],
        "InvoiceDate": ["2025-01-01", "2025-01-01", "2025-01-02", "bad", "2025-01-05", "2025-01-06"],
        "Quantity": [1, 1, -2, 1, 2, 1000],
        "UnitPrice": [10, 10, 12, 9, -1, 100],
    })
    report = validate_dataframe(frame, {field: field for field in REQUIRED_FIELDS})
    names = {issue.name for issue in report.issues}
    assert {"Duplicate records", "Invalid InvoiceDate",
            "Negative Quantity / possible return or adjustment", "Negative UnitPrice",
            "Missing InvoiceNo"}.issubset(names)
    assert any("outliers" in name.lower() for name in names)
    assert report.critical_count > 0


def test_missing_required_mapping_raises():
    frame = pd.DataFrame({"Invoice": ["1"], "Qty": [1], "Price": [10]})
    mapping = {"InvoiceNo": "Invoice", "InvoiceDate": None, "Quantity": "Qty", "UnitPrice": "Price"}
    with pytest.raises(ColumnMappingError):
        apply_column_mapping(frame, mapping)


def test_mapping_collision_with_existing_canonical_column_is_rejected():
    frame = pd.DataFrame({
        "InvoiceNo": ["A1"], "Invoice": ["A2"], "InvoiceDate": ["2025-01-01"],
        "Quantity": [1], "UnitPrice": [10],
    })
    mapping = {"InvoiceNo": "Invoice", "InvoiceDate": "InvoiceDate", "Quantity": "Quantity", "UnitPrice": "UnitPrice"}
    with pytest.raises(ColumnMappingError, match="đã có cột"):
        apply_column_mapping(frame, mapping)


def test_cleaning_preserves_raw_and_classifies_returns_and_cancellations():
    raw = retail_csv_bytes()
    loaded = load_uploaded_file("sales.csv", raw)
    original = loaded.frame.copy(deep=True)
    mapping = suggest_column_mapping(list(loaded.frame.columns))
    processed, summary = clean_and_transform(loaded.frame, mapping, CleaningConfig())
    pd.testing.assert_frame_equal(loaded.frame, original)
    assert "UNKNOWN_ADJUSTMENT" in set(processed["LineType"])
    assert "RETURN_TRANSACTION" not in set(processed["LineType"])
    assert "IsCancelled" in processed.columns
    assert "GrossRevenue" in processed.columns
    assert "ReturnValue" in processed.columns
    assert "NetRevenue" in processed.columns
    assert not processed["InvoiceNo"].astype(str).str.startswith("C").any()
    assert "LineAmount" in processed.columns and "IsOutlier" in processed.columns
    assert summary["input_rows"] == 8
    assert summary["output_rows"] == 3
    assert summary["counts"]["duplicate_rows_removed"] == 1
    assert summary["counts"]["cancelled_rows_removed"] == 1
    assert summary["counts"]["invalid_date_rows_removed"] == 1
    assert summary["counts"]["invalid_numeric_rows_removed"] == 1
    assert summary["counts"]["negative_unit_price_rows_removed"] == 1


def test_cleaning_can_fill_optional_null_text_fields_without_touching_raw():
    frame = pd.DataFrame({
        "InvoiceNo": ["A1"], "InvoiceDate": ["2025-01-01"],
        "Quantity": [1], "UnitPrice": [10], "Product": [None],
    })
    original = frame.copy(deep=True)
    mapping = {"InvoiceNo": "InvoiceNo", "InvoiceDate": "InvoiceDate",
               "Quantity": "Quantity", "UnitPrice": "UnitPrice", "Product": "Product"}
    processed, summary = clean_and_transform(frame, mapping, CleaningConfig(optional_null_policy="fill_unknown"))
    assert processed.loc[0, "Product"] == "Unknown"
    assert summary["counts"]["product_nulls_filled"] == 1
    pd.testing.assert_frame_equal(frame, original)


def test_local_storage_keeps_raw_bytes_and_multiple_datasets(tmp_path):
    storage = LocalStorage(tmp_path / "store")
    raw = retail_csv_bytes()
    first, _ = create_dataset(storage, name="Retail One", filename="one.csv", raw_bytes=raw)
    second, _ = create_dataset(storage, name="Retail Two", filename="two.csv", raw_bytes=raw)
    assert first["id"] != second["id"]
    assert storage.read_raw_bytes(first["id"]) == raw
    assert len(storage.list_datasets()) == 2


def test_etl_success_saves_processed_data_and_history(tmp_path):
    storage = LocalStorage(tmp_path / "store")
    metadata, _ = create_dataset(storage, name="Retail", filename="retail.csv", raw_bytes=retail_csv_bytes())
    run = run_etl(storage, metadata["id"], CleaningConfig())
    assert run["status"] == "SUCCEEDED"
    assert run["input_rows"] == 8 and run["output_rows"] == 3
    assert run["processing_id"]
    assert len(storage.list_etl_runs(metadata["id"])) == 1
    processed = storage.read_processed_frame(metadata["id"])
    assert not processed.empty and "LineType" in processed.columns
    assert storage.get_dataset(metadata["id"])["status"] == "ETL_PROCESSED"


def test_etl_failure_is_recorded_when_required_mapping_is_missing(tmp_path):
    storage = LocalStorage(tmp_path / "store")
    raw = b"Invoice,Qty,Price\nA1,1,10\n"
    metadata, _ = create_dataset(storage, name="Missing Date", filename="missing.csv", raw_bytes=raw)
    run = run_etl(storage, metadata["id"])
    assert run["status"] == "FAILED"
    assert "InvoiceDate" in run["error"]
    assert storage.list_etl_runs(metadata["id"])[0]["status"] == "FAILED"


def test_empty_dataset_is_critical_and_cannot_process():
    frame = pd.DataFrame(columns=["InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"])
    report = validate_dataframe(frame, {field: field for field in REQUIRED_FIELDS})
    assert not report.can_process
    assert any(issue.name == "Empty dataset" for issue in report.issues)


def test_etl_fails_and_records_history_when_all_rows_are_cancelled(tmp_path):
    storage = LocalStorage(tmp_path / "store")
    raw = b"InvoiceNo,InvoiceDate,Quantity,UnitPrice\nC100,2025-01-01,1,10\n"
    metadata, _ = create_dataset(storage, name="Cancelled only", filename="cancelled.csv", raw_bytes=raw)
    run = run_etl(storage, metadata["id"])
    assert run["status"] == "FAILED"
    assert "không còn bản ghi hợp lệ" in run["error"].lower()
    assert storage.list_etl_runs(metadata["id"])[0]["status"] == "FAILED"


def test_dataset_persists_manual_csv_delimiter_setting(tmp_path):
    storage = LocalStorage(tmp_path / "store")
    raw = "Invoice;Order Date;Qty;Price\nA1;01/01/2025;2;10\n".encode("utf-8")
    metadata, _ = create_dataset(
        storage, name="Manual CSV settings", filename="manual.csv", raw_bytes=raw,
        encoding="utf-8", delimiter=";",
    )
    assert metadata["delimiter"] == ";"
    assert run_etl(storage, metadata["id"])["status"] == "SUCCEEDED"
    assert storage.read_raw_bytes(metadata["id"]) == raw
