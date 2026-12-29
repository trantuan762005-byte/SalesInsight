from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data.loader import load_uploaded_file
from src.data.mapping import suggest_column_mapping, validate_column_mapping


def prepare_upload(filename: str, raw_bytes: bytes, sheet_name: str | None = None, encoding: str | None = None, delimiter: str | None = None):
    loaded = load_uploaded_file(filename, raw_bytes, sheet_name=sheet_name, encoding=encoding, delimiter=delimiter)
    return loaded, suggest_column_mapping(list(loaded.frame.columns))


def create_dataset(
    storage,
    *,
    name: str,
    filename: str,
    raw_bytes: bytes,
    sheet_name: str | None = None,
    encoding: str | None = None,
    delimiter: str | None = None,
):
    if not name or not name.strip():
        raise ValueError("Dataset name không được để trống.")
    loaded, mapping = prepare_upload(filename, raw_bytes, sheet_name, encoding, delimiter)
    valid, missing, mapping_errors = validate_column_mapping(mapping, list(loaded.frame.columns))
    metadata: dict[str, Any] = {
        "id": str(uuid.uuid4()),
        "name": name.strip(),
        "original_filename": Path(filename).name,
        "file_type": loaded.file_type,
        "file_size_bytes": loaded.file_size_bytes,
        "row_count": int(loaded.frame.shape[0]),
        "column_count": int(loaded.frame.shape[1]),
        "columns": [str(column) for column in loaded.frame.columns],
        "sheet_name": loaded.sheet_name or sheet_name,
        "sheet_names": loaded.sheet_names,
        "encoding": loaded.encoding,
        "delimiter": loaded.delimiter,
        "column_mapping": mapping,
        "mapping_valid": valid,
        "mapping_missing_required": missing,
        "mapping_errors": mapping_errors,
        "status": "RAW_IMPORTED",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    storage.save_dataset(metadata, raw_bytes)
    return metadata, loaded
