from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from src.data.cleaner import CleaningConfig, clean_and_transform
from src.data.exceptions import ColumnMappingError, DataValidationError
from src.data.loader import load_uploaded_file
from src.data.mapping import apply_column_mapping, validate_column_mapping
from src.data.validation import validate_dataframe


def run_etl(storage, dataset_id: str, config: CleaningConfig | None = None) -> dict[str, Any]:
    started_at = datetime.now(timezone.utc)
    processing_id = str(uuid.uuid4())
    input_rows = 0
    processed = None
    selected_config = config or CleaningConfig()
    try:
        metadata = storage.get_dataset(dataset_id)
        raw_bytes = storage.read_raw_bytes(dataset_id)
        loaded = load_uploaded_file(
            metadata["original_filename"], raw_bytes,
            sheet_name=metadata.get("sheet_name"),
            encoding=metadata.get("encoding"),
            delimiter=metadata.get("delimiter"),
        )
        input_rows = int(loaded.frame.shape[0])
        mapping = metadata.get("column_mapping") or {}
        valid, missing, invalid = validate_column_mapping(mapping, list(loaded.frame.columns))
        if not valid:
            details = (["Thiếu trường bắt buộc: " + ", ".join(missing)] if missing else []) + invalid
            raise ColumnMappingError("; ".join(details))

        mapped = apply_column_mapping(loaded.frame, mapping)
        identity_mapping = {field: field if field in mapped.columns else None for field in mapping}
        quality = validate_dataframe(mapped, identity_mapping)
        processed, summary = clean_and_transform(loaded.frame, mapping, selected_config)
        if processed.empty:
            raise DataValidationError(
                "Sau khi áp dụng quy tắc làm sạch không còn bản ghi hợp lệ. Hãy xem Data Quality Report và điều chỉnh cấu hình."
            )

        completed_at = datetime.now(timezone.utc)
        run = {
            "processing_id": processing_id,
            "dataset_id": dataset_id,
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "duration_seconds": round((completed_at - started_at).total_seconds(), 4),
            "status": "SUCCEEDED",
            "input_rows": input_rows,
            "output_rows": int(len(processed)),
            "dropped_rows": int(input_rows - len(processed)),
            "warning_rows": int(quality.warning_count + quality.informational_count),
            "cleaning_rules": selected_config.to_dict(),
            "summary": summary,
            "quality_report": quality.to_dict(),
        }
        storage.save_etl_run(dataset_id, run, processed)
        if hasattr(storage, "update_dataset_status"):
            storage.update_dataset_status(dataset_id, "ETL_PROCESSED", processing_id)
        return run
    except Exception as exc:
        completed_at = datetime.now(timezone.utc)
        run = {
            "processing_id": processing_id,
            "dataset_id": dataset_id,
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "duration_seconds": round((completed_at - started_at).total_seconds(), 4),
            "status": "FAILED",
            "input_rows": input_rows,
            "output_rows": 0,
            "dropped_rows": input_rows,
            "warning_rows": 0,
            "cleaning_rules": selected_config.to_dict(),
            "error": f"{type(exc).__name__}: {exc}",
        }
        try:
            storage.save_etl_run(dataset_id, run, processed_frame=None)
            if hasattr(storage, "update_dataset_status"):
                storage.update_dataset_status(dataset_id, "ETL_FAILED", processing_id)
        except Exception as history_exc:
            run["history_save_error"] = str(history_exc)
        return run
