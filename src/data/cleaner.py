from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data.date_parser import ambiguous_date_mask, date_parse_configuration, parse_date_series
from src.data.exceptions import ColumnMappingError
from src.data.mapping import REQUIRED_FIELDS, apply_column_mapping, normalize_header, validate_column_mapping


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
    optional_null_policy: str = "keep"  # keep | fill_unknown
    outlier_policy: str = "flag_only"  # flag_only | keep_unflagged
    cancelled_invoice_prefixes: tuple[str, ...] = ("C",)
    return_marker_columns: tuple[str, ...] = (
        "TransactionType", "Type", "Status", "ReturnFlag", "IsReturn", "AdjustmentType"
    )
    return_marker_values: tuple[str, ...] = (
        "return", "returned", "refund", "refunded", "credit note", "credit_note", "rma"
    )
    return_value_policy: str = "not_calculated"  # not_calculated | explicit_return_marker
    ambiguous_date_policy: str = "warn_use_preference"  # or reject_ambiguous

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["date_parsing"] = date_parse_configuration(
            dayfirst=self.dayfirst,
            ambiguous_policy=self.ambiguous_date_policy,
        )
        return result


def _safe_count(mask: pd.Series) -> int:
    return int(mask.fillna(False).sum())


def _return_marker_mask(frame: pd.DataFrame, config: CleaningConfig) -> pd.Series:
    """Find explicit return evidence; negative quantity alone is not confirmation."""
    marker_mask = pd.Series(False, index=frame.index)
    target_values = {
        value.strip().lower().replace("-", " ").replace("_", " ")
        for value in config.return_marker_values
    }
    source_by_normalized_name = {normalize_header(column): column for column in frame.columns}
    for configured_column in config.return_marker_columns:
        source_column = source_by_normalized_name.get(normalize_header(configured_column))
        if source_column is None:
            continue
        values = frame[source_column]
        normalized = (
            values.astype("string").str.strip().str.lower()
            .str.replace("-", " ", regex=False).str.replace("_", " ", regex=False)
        )
        textual = normalized.isin(target_values)
        # Boolean marker columns are also accepted.
        boolean_true = values.map(lambda value: value is True or (value is not None and str(value).strip().lower() in {"true", "1", "yes", "y"}))
        marker_mask |= textual.fillna(False) | boolean_true.fillna(False)
    return marker_mask


def clean_and_transform(
    source_frame: pd.DataFrame,
    mapping: dict[str, str | None],
    config: CleaningConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create a processed copy; never mutate the source DataFrame or stored Raw Data."""
    config = config or CleaningConfig()
    valid, missing, invalid = validate_column_mapping(mapping, list(source_frame.columns))
    if not valid:
        raise ColumnMappingError(
            "; ".join(((['Missing: ' + ', '.join(missing)] if missing else []) + invalid))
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

    # Derive cancellation state before filtering so the rule is controlled by
    # remove_cancelled_invoices and the processed records can preserve the flag.
    prefixes = tuple(prefix.strip().upper() for prefix in config.cancelled_invoice_prefixes if prefix.strip())
    invoice_text = frame["InvoiceNo"].astype("string").str.upper() if "InvoiceNo" in frame else pd.Series("", index=frame.index, dtype="string")
    is_cancelled = invoice_text.map(
        lambda value: bool(value) and any(str(value).startswith(prefix) for prefix in prefixes)
    ).astype(bool)
    frame["IsCancelled"] = is_cancelled
    counts["cancelled_rows_detected"] = _safe_count(is_cancelled)

    if "InvoiceDate" in frame:
        original_date = frame["InvoiceDate"].copy()
        ambiguous_mask = ambiguous_date_mask(original_date)
        parsed_dates = parse_date_series(original_date, dayfirst=config.dayfirst)
        if config.ambiguous_date_policy == "reject_ambiguous":
            parsed_dates = parsed_dates.mask(ambiguous_mask)
        elif config.ambiguous_date_policy != "warn_use_preference":
            raise ValueError("ambiguous_date_policy must be 'warn_use_preference' or 'reject_ambiguous'")
        invalid_date_mask = original_date.notna() & original_date.astype("string").str.strip().ne("") & parsed_dates.isna()
        frame["InvoiceDate"] = parsed_dates
        counts["ambiguous_dates_detected"] = _safe_count(ambiguous_mask)
    else:
        ambiguous_mask = pd.Series(False, index=frame.index)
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

    # Cancellation filtering now correctly honors the user's explicit rule.
    if config.remove_cancelled_invoices:
        counts["cancelled_rows_removed"] = _safe_count(frame["IsCancelled"])
        frame = frame.loc[~frame["IsCancelled"]].copy()
    else:
        counts["cancelled_rows_removed"] = 0
        counts["cancelled_rows_retained"] = _safe_count(frame["IsCancelled"])

    required_missing_mask = required_missing_mask.loc[frame.index]
    invalid_date_mask = invalid_date_mask.loc[frame.index]
    invalid_numeric_mask = invalid_numeric_mask.loc[frame.index]
    ambiguous_mask = ambiguous_mask.loc[frame.index]

    if config.drop_missing_required:
        counts["missing_required_rows_removed"] = _safe_count(required_missing_mask)
        frame = frame.loc[~required_missing_mask].copy()
        invalid_date_mask = invalid_date_mask.loc[frame.index]
        invalid_numeric_mask = invalid_numeric_mask.loc[frame.index]
        ambiguous_mask = ambiguous_mask.loc[frame.index]

    if config.drop_invalid_dates and "InvoiceDate" in frame:
        # reject_ambiguous turns ambiguous dates into invalid values; the default
        # policy parses using the selected preference but preserves a warning count.
        counts["invalid_date_rows_removed"] = _safe_count(invalid_date_mask)
        frame = frame.loc[~invalid_date_mask].copy()
        invalid_numeric_mask = invalid_numeric_mask.loc[frame.index]
        ambiguous_mask = ambiguous_mask.loc[frame.index]

    if config.drop_invalid_numeric:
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

    # Return classification requires explicit source evidence in addition to a
    # negative quantity. Otherwise it is an unknown adjustment, not a verified return.
    explicit_return = _return_marker_mask(frame, config)
    quantity = pd.to_numeric(frame.get("Quantity", pd.Series(index=frame.index, dtype=float)), errors="coerce")
    line_type = pd.Series("UNKNOWN_ADJUSTMENT", index=frame.index, dtype="object")
    line_type.loc[quantity > 0] = "NORMAL_SALE"
    if config.classify_returns:
        confirmed_return = (quantity < 0) & explicit_return & ~frame["IsCancelled"]
        line_type.loc[confirmed_return] = "RETURN_TRANSACTION"
    line_type.loc[frame["IsCancelled"]] = "CANCELLED_TRANSACTION"
    frame["LineType"] = line_type

    if "Quantity" in frame and "UnitPrice" in frame:
        frame["LineAmount"] = frame["Quantity"] * frame["UnitPrice"]
    elif "LineAmount" not in frame:
        frame["LineAmount"] = np.nan

    # Only normal sales contribute GrossRevenue. ReturnValue includes explicitly
    # identified returns only; unknown adjustments and cancellations are excluded.
    if config.return_value_policy not in {"not_calculated", "explicit_return_marker"}:
        raise ValueError("return_value_policy must be 'not_calculated' or 'explicit_return_marker'")
    frame["GrossRevenue"] = np.where(frame["LineType"].eq("NORMAL_SALE"), frame["LineAmount"].clip(lower=0), 0.0)
    if config.return_value_policy == "explicit_return_marker":
        frame["ReturnValue"] = np.where(frame["LineType"].eq("RETURN_TRANSACTION"), frame["LineAmount"].abs(), 0.0)
        frame["ReturnValueStatus"] = np.where(frame["LineType"].eq("RETURN_TRANSACTION"), "CALCULATED_FROM_EXPLICIT_MARKER", "NOT_A_RETURN")
    else:
        frame["ReturnValue"] = 0.0
        frame["ReturnValueStatus"] = np.where(frame["LineType"].eq("RETURN_TRANSACTION"), "NOT_CALCULATED_POLICY_DISABLED", "NOT_A_RETURN")
    frame["NetRevenue"] = frame["GrossRevenue"] - frame["ReturnValue"]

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

    counts["normal_sale_rows"] = int(frame["LineType"].eq("NORMAL_SALE").sum())
    counts["return_transaction_rows"] = int(frame["LineType"].eq("RETURN_TRANSACTION").sum())
    counts["cancelled_transaction_rows"] = int(frame["LineType"].eq("CANCELLED_TRANSACTION").sum())
    counts["unknown_adjustment_rows"] = int(frame["LineType"].eq("UNKNOWN_ADJUSTMENT").sum())
    frame = frame.reset_index(drop=True)
    output_rows = len(frame)
    counts["input_rows"] = input_rows
    counts["output_rows"] = output_rows
    counts["rows_removed"] = max(input_rows - output_rows, 0)
    counts["rows_flagged_or_informational"] = counts.get("outlier_rows_flagged", 0) + counts.get("ambiguous_dates_detected", 0)

    summary = {
        "input_rows": input_rows,
        "output_rows": output_rows,
        "dropped_rows": max(input_rows - output_rows, 0),
        "warning_rows": counts.get("outlier_rows_flagged", 0) + counts.get("ambiguous_dates_detected", 0),
        "counts": counts,
        "rules": rules,
        "date_parsing_configuration": rules["date_parsing"],
    }
    return frame, summary
