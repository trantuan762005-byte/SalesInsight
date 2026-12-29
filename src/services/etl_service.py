from __future__ import annotations

import copy
import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any

from src.data.cleaner import CleaningConfig, clean_and_transform
from src.data.date_parser import date_parse_configuration
from src.data.exceptions import ColumnMappingError, DataValidationError
from src.data.loader import load_uploaded_file
from src.data.mapping import apply_column_mapping, validate_column_mapping
from src.data.validation import validate_dataframe


def run_etl(
    storage,
    dataset_id: str,
    config: CleaningConfig | None = None,
    *,
    mapping: dict[str, str | None] | None = None,
    sheet_name: str | None = None,
    encoding: str | None = None,
    delimiter: str | None = None,
) -> dict[str, Any]:
    """Execute one reproducible ETL run with immutable configuration snapshots."""
    selected_config = copy.deepcopy(config or CleaningConfig())
    started_at = datetime.now(timezone.utc)
    processing_id = str(uuid.uuid4())
    input_rows = 0
    raw_file_hash: str | None = None
    metadata: dict[str, Any] = {}
    run_snapshot: dict[str, Any] = {
        "dataset_id": dataset_id,
        "processing_id": processing_id,
        "column_mapping": copy.deepcopy(mapping or {}),
        "cleaning_configuration": selected_config.to_dict(),
        "cleaning_rules": selected_config.to_dict(),
        "selected_sheet": sheet_name,
        "csv_encoding": encoding,
        "csv_delimiter": delimiter,
        "processing_timestamp": started_at.isoformat(),
        "started_at": started_at.isoformat(),
    }

    try:
        metadata = storage.get_dataset(dataset_id)
        selected_mapping = copy.deepcopy(
            mapping if mapping is not None else metadata.get("column_mapping") or {}
        )
        selected_sheet = sheet_name if sheet_name is not None else metadata.get("sheet_name")
        selected_encoding = encoding if encoding is not None else metadata.get("encoding")
        selected_delimiter = delimiter if delimiter is not None else metadata.get("delimiter")

        run_snapshot.update({
            "column_mapping": selected_mapping,
            "cleaning_configuration": selected_config.to_dict(),
            "cleaning_rules": selected_config.to_dict(),
            "selected_sheet": selected_sheet,
            "csv_encoding": selected_encoding,
            "csv_delimiter": selected_delimiter,
            "date_parsing_configuration": date_parse_configuration(
                dayfirst=selected_config.dayfirst,
                ambiguous_policy=selected_config.ambiguous_date_policy,
            ),
        })

        raw_bytes = storage.read_raw_bytes(dataset_id)
        raw_file_hash = hashlib.sha256(raw_bytes).hexdigest()
        expected_hash = metadata.get("raw_file_hash")
        if expected_hash and raw_file_hash != expected_hash:
            raise DataValidationError(
                "Raw File Hash không khớp metadata. Raw Data có thể đã bị thay đổi; ETL bị dừng."
            )
        run_snapshot["raw_file_hash"] = raw_file_hash

        loaded = load_uploaded_file(
            metadata["original_filename"],
            raw_bytes,
            sheet_name=selected_sheet,
            encoding=selected_encoding,
            delimiter=selected_delimiter,
        )
        input_rows = int(loaded.frame.shape[0])
        valid, missing, invalid = validate_column_mapping(
            selected_mapping, list(loaded.frame.columns)
        )
        if not valid:
            messages = (["Thiếu trường bắt buộc: " + ", ".join(missing)] if missing else []) + invalid
            raise ColumnMappingError("; ".join(messages))

        mapped = apply_column_mapping(loaded.frame, selected_mapping)
        identity_mapping = {
            field: field if field in mapped.columns else None
            for field in selected_mapping
        }
        quality = validate_dataframe(
            mapped,
            identity_mapping,
            dayfirst=selected_config.dayfirst,
            cancelled_invoice_prefixes=selected_config.cancelled_invoice_prefixes,
        )
        processed, summary = clean_and_transform(
            loaded.frame, selected_mapping, selected_config
        )
        if processed.empty:
            raise DataValidationError(
                "Sau khi áp dụng quy tắc làm sạch không còn bản ghi hợp lệ. "
                "Hãy xem Data Quality Report và điều chỉnh cấu hình."
            )

        completed_at = datetime.now(timezone.utc)
        run = {
            **run_snapshot,
            "completed_at": completed_at.isoformat(),
            "duration_seconds": round((completed_at - started_at).total_seconds(), 4),
            "status": "SUCCEEDED",
            "input_rows": input_rows,
            "output_rows": int(len(processed)),
            "dropped_rows": int(input_rows - len(processed)),
            "warning_rows": int(quality.warning_count + quality.informational_count),
            "summary": summary,
            "quality_report": quality.to_dict(),
        }
        # Persist the immutable run before updating the dataset's convenience status.
        storage.save_etl_run(dataset_id, run, processed)
        try:
            if hasattr(storage, "update_dataset_status"):
                storage.update_dataset_status(dataset_id, "ETL_PROCESSED", processing_id)
        except Exception as status_exc:
            run["dataset_status_update_warning"] = str(status_exc)
        return run

    except Exception as exc:
        completed_at = datetime.now(timezone.utc)
        failed_run = {
            **run_snapshot,
            "raw_file_hash": raw_file_hash or run_snapshot.get("raw_file_hash"),
            "completed_at": completed_at.isoformat(),
            "duration_seconds": round((completed_at - started_at).total_seconds(), 4),
            "status": "FAILED",
            "input_rows": input_rows,
            "output_rows": 0,
            "dropped_rows": input_rows,
            "warning_rows": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }
        try:
            storage.save_etl_run(dataset_id, failed_run, processed_frame=None)
        except Exception as history_exc:
            failed_run["history_save_error"] = (
                f"{type(history_exc).__name__}: {history_exc}"
            )
        return failed_run
