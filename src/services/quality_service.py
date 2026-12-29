from __future__ import annotations

from src.data.loader import load_uploaded_file
from src.data.mapping import apply_column_mapping
from src.data.validation import validate_dataframe


def preview_quality(storage, dataset_id: str):
    metadata = storage.get_dataset(dataset_id)
    raw = storage.read_raw_bytes(dataset_id)
    loaded = load_uploaded_file(
        metadata["original_filename"], raw,
        sheet_name=metadata.get("sheet_name"),
        encoding=metadata.get("encoding"),
        delimiter=metadata.get("delimiter"),
    )
    mapped = apply_column_mapping(loaded.frame, metadata.get("column_mapping", {}))
    identity = {field: field if field in mapped.columns else None for field in metadata.get("column_mapping", {})}
    return loaded.frame, mapped, validate_dataframe(mapped, identity)
