from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data.exceptions import ColumnMappingError
from src.data.mapping import REQUIRED_FIELDS, apply_column_mapping, validate_column_mapping


@dataclass
class CleaningConfig:
    drop_exact_duplicates: bool = True
    drop_missing_required: bool = True
    drop_invalid_dates: bool = True
    drop_invalid_numeric: bool = True
    drop_negative_unit_price: bool = True
    remove_cancelled_invoices: bool = True
    classify_returns: bool = True
    dayfirst: bool = True
    optional_null_policy: str = "keep"
    outlier_policy: str = "flag_only"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_count(mask: pd.Series) -> int:
    return int(mask.fillna(False).sum())


def clean_and_transform(
    source_frame: pd.DataFrame,
    mapping: dict[str, str | None],
    config: CleaningConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create a processed copy. The input/raw frame is never modified."""
    config = config or CleaningConfig()
    valid, missing, invalid = validate_column_mapping(mapping, list(source_frame.columns))
    if not valid:
        raise ColumnMappingError(
            "; ".join(((["Missing: " + ", ".join(missing)] if missing else []) + invalid))
        )

    frame = apply_column_mapping(source_frame, mapping)
    input_rows = len(frame)
    rules: dict[str, Any] = config.to_dict()
    counts: dict[str, int] = {}

    required_missing_mask = pd.Series(False, index=frame.index)
    for field in REQUIRED_FIELDS:
        if field in frame:
            required_missing_mask |= frame[field].isna() | frame[field].astype("string").str.strip().eq("").fillna(True)

    if config.drop_exact_duplicates:
        duplicate_mask = frame.duplicated(keep="first")
        counts["duplicate_rows_removed"] = _safe_count(duplicate_mask)
        frame = frame.loc[~duplicate_mask].copy()
        required_missing_mask = required_missing_mask.loc[frame.index]

    if "InvoiceNo" in frame:
        frame["InvoiceNo"] = frame["InvoiceNo"].astype("string").str.strip()
    if "InvoiceDate" in frame:
        original_date = frame["InvoiceDate"].copy()
        parsed_dates = pd.to_datetime(original_date, errors="coerce", dayfirst=config.dayfirst)
        invalid_date_mask = original_date.notna() & original_date.astype("string").str.strip().ne("") & parsed_dates.isna()
        frame["InvoiceDate"] = parsed_dates
    else:
        invalid_date_mask = pd.Series(False, index=frame.index)

    invalid_numeric_mask = pd.Series(False, index=frame.index)
    for field in ("Quantity", "UnitPrice"):
        if field in frame:
            original_numeric = frame[field].copy()
            cleaned = original_numeric.astype("string").str.replace(",", ".", regex=False).str.replace(r"[^0-9.\-+]", "", regex=True)
            converted = pd.to_numeric(cleaned, errors="coerce")
            has_source_value = original_numeric.notna() & original_numeric.astype("string").str.strip().ne("")
            invalid_numeric_mask |= has_source_value & converted.isna()
            frame[field] = converted

    if "InvoiceNo" in frame:
        cancelled_mask = frame["InvoiceNo"].astype("string").str.upper().str.startswith("C", na=False)
        counts["cancelled_rows_removed"] = _safe_count(cancelled_mask)
        frame = frame.loc[~cancelled_mask].copy()
        required_missing_mask = required_missing_mask.loc[frame.index]
        invalid_date_mask = invalid_date_mask.loc[frame.index]
        invalid_numeric_mask = invalid_numeric_mask.loc[frame.index]

    if config.drop_missing_required:
        required_missing_mask = required_missing_mask.loc[frame.index]
        counts["missing_required_rows_removed"] = _safe_count(required_missing_mask)
        frame = frame.loc[~required_missing_mask].copy()
        invalid_date_mask = invalid_date_mask.loc[frame.index]
        invalid_numeric_mask = invalid_numeric_mask.loc[frame.index]

    if config.drop_invalid_dates and "InvoiceDate" in frame:
        invalid_date_mask = invalid_date_mask.loc[frame.index]
        counts["invalid_date_rows_removed"] = _safe_count(invalid_date_mask)
        frame = frame.loc[~invalid_date_mask].copy()
        invalid_numeric_mask = invalid_numeric_mask.loc[frame.index]

    if config.drop_invalid_numeric:
        invalid_numeric_mask = invalid_numeric_mask.loc[frame.index]
        counts["invalid_numeric_rows_removed"] = _safe_count(invalid_numeric_mask)
        frame = frame.loc[~invalid_numeric_mask].copy()

    if config.drop_negative_unit_price and "UnitPrice" in frame:
        negative_price_mask = frame["UnitPrice"] < 0
        counts["negative_unit_price_rows_removed"] = _safe_count(negative_price_mask)
        frame = frame.loc[~negative_price_mask].copy()

    optional_text_fields = ["Product", "StockCode", "Category", "CustomerID", "Country", "Region"]
    if config.optional_null_policy == "fill_unknown":
        for field in optional_text_fields:
            if field in frame:
                counts[f"{field.lower()}_nulls_filled"] = int(frame[field].isna().sum())
                frame[field] = frame[field].fillna("Unknown")
    elif config.optional_null_policy != "keep":
        raise ValueError("optional_null_policy must be 'keep' or 'fill_unknown'")

    if "Quantity" in frame:
        frame["LineType"] = np.where(frame["Quantity"] < 0, "RETURN", "SALE") if config.classify_returns else "SALE"
    else:
        frame["LineType"] = "SALE"

    if "Quantity" in frame and "UnitPrice" in frame:
        frame["LineAmount"] = frame["Quantity"] * frame["UnitPrice"]
    elif "LineAmount" not in frame:
        frame["LineAmount"] = np.nan

    outlier_mask = pd.Series(False, index=frame.index)
    for field in ("Quantity", "UnitPrice", "LineAmount"):
        if field in frame:
            values = pd.to_numeric(frame[field], errors="coerce")
            valid_values = values.dropna()
            if len(valid_values) >= 4:
                q1, q3 = valid_values.quantile([0.25, 0.75])
                iqr = q3 - q1
                if iqr > 0:
                    outlier_mask |= values.lt(q1 - 1.5 * iqr) | values.gt(q3 + 1.5 * iqr)
    frame["IsOutlier"] = outlier_mask.fillna(False)
    counts["outlier_rows_flagged"] = _safe_count(frame["IsOutlier"])

    if config.outlier_policy == "keep_unflagged":
        counts["outlier_rows_removed"] = _safe_count(frame["IsOutlier"])
        frame = frame.loc[~frame["IsOutlier"]].copy()
    elif config.outlier_policy != "flag_only":
        raise ValueError("outlier_policy must be 'flag_only' or 'keep_unflagged'")

    frame = frame.reset_index(drop=True)
    output_rows = len(frame)
    counts["input_rows"] = input_rows
    counts["output_rows"] = output_rows
    counts["rows_removed"] = max(input_rows - output_rows, 0)
    counts["rows_flagged_or_informational"] = counts.get("outlier_rows_flagged", 0)

    summary = {
        "input_rows": input_rows,
        "output_rows": output_rows,
        "dropped_rows": max(input_rows - output_rows, 0),
        "warning_rows": counts.get("outlier_rows_flagged", 0),
        "counts": counts,
        "rules": rules,
    }
    return frame, summary
