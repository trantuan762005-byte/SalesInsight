from __future__ import annotations

import hashlib
import os
import uuid

import pandas as pd
import pytest

from src.data.cleaner import CleaningConfig, clean_and_transform
from src.data.date_parser import ambiguous_date_mask, parse_date_series
from src.data.mapping import REQUIRED_FIELDS
from src.data.validation import validate_dataframe
from src.services.dataset_service import create_dataset
from src.services.etl_service import run_etl
from src.storage.local_storage import LocalStorage
from src.data.exceptions import StorageError


def identity_mapping(frame: pd.DataFrame) -> dict[str, str | None]:
    return {field: field if field in frame.columns else None for field in REQUIRED_FIELDS}


def basic_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "InvoiceNo": ["S001", "C002", "R003", "A004", "Z005"],
        "InvoiceDate": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05"],
        "Quantity": [2, 1, -2, -1, 0],
        "UnitPrice": [10, 12, 5, 7, 0],
        "TransactionType": ["SALE", "SALE", "RETURN", None, "ADJUSTMENT"],
        "StockCode": ["P1", "P2", "P3", "P4", "P5"],
    })


def test_remove_cancelled_invoices_true_removes_and_flags_before_filtering():
    frame = basic_frame()
    processed, summary = clean_and_transform(
        frame, identity_mapping(frame),
        CleaningConfig(remove_cancelled_invoices=True, drop_exact_duplicates=False),
    )
    assert "C002" not in set(processed["InvoiceNo"])
    assert "IsCancelled" in processed.columns
    assert not processed["IsCancelled"].any()
    assert summary["counts"]["cancelled_rows_detected"] == 1
    assert summary["counts"]["cancelled_rows_removed"] == 1


def test_remove_cancelled_invoices_false_retains_and_flags_cancelled_rows():
    frame = basic_frame()
    processed, summary = clean_and_transform(
        frame, identity_mapping(frame),
        CleaningConfig(remove_cancelled_invoices=False, drop_exact_duplicates=False),
    )
    cancelled = processed.loc[processed["InvoiceNo"] == "C002"].iloc[0]
    assert bool(cancelled["IsCancelled"]) is True
    assert cancelled["LineType"] == "CANCELLED_TRANSACTION"
    assert cancelled["GrossRevenue"] == 0
    assert cancelled["ReturnValue"] == 0
    assert cancelled["NetRevenue"] == 0
    assert summary["counts"]["cancelled_rows_removed"] == 0
    assert summary["counts"]["cancelled_rows_retained"] == 1


def test_negative_quantity_requires_explicit_return_evidence():
    frame = basic_frame()
    processed, _ = clean_and_transform(
        frame, identity_mapping(frame),
        CleaningConfig(
            remove_cancelled_invoices=False,
            drop_exact_duplicates=False,
            return_value_policy="explicit_return_marker",
        ),
    )
    returned = processed.loc[processed["InvoiceNo"] == "R003"].iloc[0]
    unknown = processed.loc[processed["InvoiceNo"] == "A004"].iloc[0]
    normal = processed.loc[processed["InvoiceNo"] == "S001"].iloc[0]
    assert returned["LineType"] == "RETURN_TRANSACTION"
    assert unknown["LineType"] == "UNKNOWN_ADJUSTMENT"
    assert normal["LineType"] == "NORMAL_SALE"
    assert returned["LineAmount"] == -10
    assert returned["ReturnValue"] == 10
    assert returned["GrossRevenue"] == 0
    assert returned["NetRevenue"] == -10
    assert unknown["ReturnValue"] == 0
    assert unknown["NetRevenue"] == 0
    assert normal["GrossRevenue"] == 20
    assert normal["NetRevenue"] == 20


def test_return_value_is_not_calculated_without_explicit_policy():
    frame = pd.DataFrame({
        "InvoiceNo": ["R1"], "InvoiceDate": ["2025-01-01"],
        "Quantity": [-1], "UnitPrice": [10], "TransactionType": ["RETURN"],
    })
    processed, _ = clean_and_transform(frame, identity_mapping(frame), CleaningConfig())
    row = processed.iloc[0]
    assert row["LineType"] == "RETURN_TRANSACTION"
    assert row["ReturnValue"] == 0
    assert row["ReturnValueStatus"] == "NOT_CALCULATED_POLICY_DISABLED"
    assert row["NetRevenue"] == 0


def test_dayfirst_and_monthfirst_are_explicit_and_ambiguous_date_is_detected():
    values = pd.Series(["01/02/2025"])
    assert bool(ambiguous_date_mask(values).iloc[0])
    dayfirst = parse_date_series(values, dayfirst=True).iloc[0]
    monthfirst = parse_date_series(values, dayfirst=False).iloc[0]
    assert dayfirst.strftime("%Y-%m-%d") == "2025-02-01"
    assert monthfirst.strftime("%Y-%m-%d") == "2025-01-02"


def test_reject_ambiguous_date_policy_marks_ambiguous_as_invalid_for_cleaning():
    frame = pd.DataFrame({
        "InvoiceNo": ["A1"], "InvoiceDate": ["01/02/2025"],
        "Quantity": [1], "UnitPrice": [10],
    })
    config = CleaningConfig(dayfirst=True, ambiguous_date_policy="reject_ambiguous")
    processed, summary = clean_and_transform(frame, identity_mapping(frame), config)
    assert processed.empty
    assert summary["counts"]["ambiguous_dates_detected"] == 1
    assert summary["counts"]["invalid_date_rows_removed"] == 1


def test_validation_separates_data_errors_business_warnings_and_information():
    frame = basic_frame()
    frame.loc[0, "UnitPrice"] = "not-a-price"
    report = validate_dataframe(frame, identity_mapping(frame))
    assert report.data_error_count > 0
    assert report.business_warning_count >= 0
    assert report.informational_issue_count > 0
    names = {issue.name for issue in report.issues}
    assert "Invalid UnitPrice" in names
    assert "Negative Quantity / possible return or adjustment" in names
    quantity_issue = next(issue for issue in report.issues if issue.name.startswith("Negative Quantity"))
    assert quantity_issue.category == "Informational Issues"


def test_duplicate_invoice_line_is_flagged_separately_from_full_duplicate():
    frame = pd.DataFrame({
        "InvoiceNo": ["A1", "A1"],
        "InvoiceDate": ["2025-01-01", "2025-01-01"],
        "Quantity": [1, 1],
        "UnitPrice": [10, 10],
        "StockCode": ["SKU-1", "SKU-1"],
        "Description": ["first source note", "different note"],
    })
    report = validate_dataframe(frame, identity_mapping(frame))
    names = {issue.name for issue in report.issues}
    assert "Duplicate invoice lines" in names
    assert "Duplicate records" not in names


def test_raw_hash_is_stored_and_verified_without_modifying_original_bytes(tmp_path):
    storage = LocalStorage(tmp_path / "store")
    raw = b"InvoiceNo,InvoiceDate,Quantity,UnitPrice\nA1,2025-01-01,1,10\n"
    metadata, _ = create_dataset(storage, name="Hash proof", filename="sales.csv", raw_bytes=raw)
    assert metadata["raw_file_hash"] == hashlib.sha256(raw).hexdigest()
    assert storage.read_raw_bytes(metadata["id"]) == raw
    run = run_etl(storage, metadata["id"])
    assert run["status"] == "SUCCEEDED"
    assert run["raw_file_hash"] == hashlib.sha256(raw).hexdigest()
    assert storage.read_raw_bytes(metadata["id"]) == raw


def test_raw_hash_mismatch_stops_etl_and_preserves_failure_record(tmp_path):
    storage = LocalStorage(tmp_path / "store")
    raw = b"InvoiceNo,InvoiceDate,Quantity,UnitPrice\nA1,2025-01-01,1,10\n"
    metadata, _ = create_dataset(storage, name="Tamper check", filename="sales.csv", raw_bytes=raw)
    stored_metadata = storage.get_dataset(metadata["id"])
    raw_path = storage._dataset_dir(metadata["id"]) / stored_metadata["raw_relative_path"]
    raw_path.write_bytes(raw + b"tampered")
    run = run_etl(storage, metadata["id"])
    assert run["status"] == "FAILED"
    assert "integrity check failed" in run["error"].lower()
    assert storage.list_etl_runs(metadata["id"])[0]["status"] == "FAILED"


def test_each_etl_run_snapshots_mapping_and_date_configuration_independently(tmp_path):
    storage = LocalStorage(tmp_path / "store")
    raw = (
        b"InvoiceRef,InvoiceAlt,DateLegacy,DateAlt,QtyLegacy,QtyAlt,PriceLegacy,PriceAlt\n"
        b"INV-1,ALT-1,01/02/2025,02/01/2025,2,3,10,20\n"
    )
    metadata, _ = create_dataset(storage, name="Mapping versions", filename="mapping.csv", raw_bytes=raw)
    mapping_a = {
        "InvoiceNo": "InvoiceRef", "InvoiceDate": "DateLegacy",
        "Quantity": "QtyLegacy", "UnitPrice": "PriceLegacy",
    }
    mapping_b = {
        "InvoiceNo": "InvoiceAlt", "InvoiceDate": "DateAlt",
        "Quantity": "QtyAlt", "UnitPrice": "PriceAlt",
    }
    run_a = run_etl(storage, metadata["id"], CleaningConfig(dayfirst=True), mapping=mapping_a)
    storage.update_dataset_mapping(metadata["id"], mapping_b)
    run_b = run_etl(storage, metadata["id"], CleaningConfig(dayfirst=False), mapping=mapping_b)
    assert run_a["status"] == run_b["status"] == "SUCCEEDED"
    history = {run["processing_id"]: run for run in storage.list_etl_runs(metadata["id"])}
    assert history[run_a["processing_id"]]["column_mapping"] == mapping_a
    assert history[run_b["processing_id"]]["column_mapping"] == mapping_b
    assert history[run_a["processing_id"]]["date_parsing_configuration"]["date_order"] == "dayfirst"
    assert history[run_b["processing_id"]]["date_parsing_configuration"]["date_order"] == "monthfirst"
    output_a = storage.read_processed_frame(metadata["id"], run_a["processing_id"])
    output_b = storage.read_processed_frame(metadata["id"], run_b["processing_id"])
    assert output_a.loc[0, "InvoiceNo"] == "INV-1"
    assert output_b.loc[0, "InvoiceNo"] == "ALT-1"
    assert output_a.loc[0, "Quantity"] == 2
    assert output_b.loc[0, "Quantity"] == 3
    for run in (run_a, run_b):
        for key in (
            "dataset_id", "processing_id", "raw_file_hash", "column_mapping",
            "cleaning_configuration", "selected_sheet", "csv_encoding", "csv_delimiter",
            "processing_timestamp", "input_rows", "output_rows", "dropped_rows", "status",
        ):
            assert key in run


def test_failed_etl_run_does_not_overwrite_a_previous_success(tmp_path):
    storage = LocalStorage(tmp_path / "store")
    raw = b"InvoiceNo,InvoiceDate,Quantity,UnitPrice\nA1,2025-01-01,2,10\n"
    metadata, _ = create_dataset(storage, name="Keep successful run", filename="sales.csv", raw_bytes=raw)
    success = run_etl(storage, metadata["id"])
    failure = run_etl(storage, metadata["id"], mapping={"InvoiceNo": None})
    assert success["status"] == "SUCCEEDED"
    assert failure["status"] == "FAILED"
    assert len(storage.list_etl_runs(metadata["id"])) == 2
    assert storage.read_processed_frame(metadata["id"], success["processing_id"]).loc[0, "LineAmount"] == 20
    with pytest.raises(StorageError, match="chưa thành công"):
        storage.read_processed_frame(metadata["id"], failure["processing_id"])


def test_duplicate_processing_id_cannot_overwrite_local_run(tmp_path):
    storage = LocalStorage(tmp_path / "store")
    raw = b"InvoiceNo,InvoiceDate,Quantity,UnitPrice\nA1,2025-01-01,2,10\n"
    metadata, _ = create_dataset(storage, name="Duplicate run ID", filename="sales.csv", raw_bytes=raw)
    successful = run_etl(storage, metadata["id"])
    with pytest.raises(StorageError, match="đã tồn tại"):
        storage.save_etl_run(
            metadata["id"],
            dict(successful),
            storage.read_processed_frame(metadata["id"], successful["processing_id"]),
        )
    assert len(storage.list_etl_runs(metadata["id"])) == 1


@pytest.mark.integration
def test_sqlserver_transaction_rolls_back_duplicate_processing_id():
    connection_url = os.getenv("SQLSERVER_TEST_URL")
    if not connection_url:
        pytest.skip("Set SQLSERVER_TEST_URL to run SQL Server integration tests.")
    pytest.importorskip("pyodbc")
    from src.storage.sqlserver_storage import SQLServerStorage

    storage = SQLServerStorage(connection_url)
    dataset_id = str(uuid.uuid4())
    raw = b"InvoiceNo,InvoiceDate,Quantity,UnitPrice\nA1,2025-01-01,1,10\n"
    metadata = {
        "id": dataset_id, "name": "Phase 3.1 SQL Integration", "original_filename": "sales.csv",
        "file_type": "CSV", "raw_file_hash": hashlib.sha256(raw).hexdigest(),
        "created_at": pd.Timestamp.utcnow().isoformat(),
    }
    processing_id = str(uuid.uuid4())
    frame = pd.DataFrame([{"InvoiceNo": "A1", "LineAmount": 10.0}])
    run = {
        "dataset_id": dataset_id, "processing_id": processing_id,
        "started_at": pd.Timestamp.utcnow().isoformat(), "completed_at": pd.Timestamp.utcnow().isoformat(),
        "status": "SUCCEEDED", "input_rows": 1, "output_rows": 1, "dropped_rows": 0, "warning_rows": 0,
    }
    storage.save_dataset(metadata, raw)
    try:
        storage.save_etl_run(dataset_id, run, frame)
        with pytest.raises(StorageError):
            storage.save_etl_run(dataset_id, run, frame)
        assert len([item for item in storage.list_etl_runs(dataset_id) if item["processing_id"] == processing_id]) == 1
        assert storage.read_processed_frame(dataset_id, processing_id).loc[0, "LineAmount"] == 10.0
    finally:
        from sqlalchemy import text
        with storage.engine.begin() as connection:
            connection.execute(text("DELETE FROM dbo.SI_ProcessedRecords WHERE DatasetID=:id"), {"id": dataset_id})
            connection.execute(text("DELETE FROM dbo.SI_ETLRuns WHERE DatasetID=:id"), {"id": dataset_id})
            connection.execute(text("DELETE FROM dbo.SI_RawFiles WHERE DatasetID=:id"), {"id": dataset_id})
            connection.execute(text("DELETE FROM dbo.SI_Datasets WHERE DatasetID=:id"), {"id": dataset_id})
        storage.engine.dispose()
