from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping

from src.data.exceptions import ColumnMappingError

STANDARD_FIELDS = [
    "InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice", "Product",
    "StockCode", "Category", "CustomerID", "Country", "Region",
]
REQUIRED_FIELDS = ["InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"]

ALIASES = {
    "InvoiceNo": {"invoiceno", "invoicenumber", "invoice", "orderid", "orderno", "transactionid", "billno"},
    "InvoiceDate": {"invoicedate", "invoicedatetime", "orderdate", "transactiondate", "date", "createdat", "timestamp"},
    "Quantity": {"quantity", "qty", "units", "unitssold", "salesquantity"},
    "UnitPrice": {"unitprice", "price", "unitcost", "sellingprice", "productprice", "rate"},
    "Product": {"product", "productname", "item", "itemname", "description", "productdescription"},
    "StockCode": {"stockcode", "sku", "productcode", "itemcode", "itemid"},
    "Category": {"category", "productcategory", "department", "producttype", "subcategory"},
    "CustomerID": {"customerid", "customercode", "clientid", "buyerid", "customer"},
    "Country": {"country", "nation", "countryname"},
    "Region": {"region", "state", "province", "territory", "area"},
}


def normalize_header(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", text.lower())


def suggest_column_mapping(columns: list[object]) -> dict[str, str | None]:
    normalized: dict[str, list[str]] = {}
    for column in columns:
        normalized.setdefault(normalize_header(column), []).append(str(column))
    result: dict[str, str | None] = {}
    for field in STANDARD_FIELDS:
        exact_key = normalize_header(field)
        alias_keys = sorted(normalize_header(alias) for alias in ALIASES.get(field, set()))
        candidate_keys = [exact_key, *[key for key in alias_keys if key != exact_key]]
        match = next((normalized[key][0] for key in candidate_keys if key in normalized), None)
        result[field] = match
    return result


def validate_column_mapping(
    mapping: Mapping[str, str | None],
    source_columns: list[object],
) -> tuple[bool, list[str], list[str]]:
    source_names = {str(column) for column in source_columns}
    missing = [field for field in REQUIRED_FIELDS if not mapping.get(field)]
    invalid = [
        f"{field}: không tìm thấy cột nguồn '{source}'"
        for field, source in mapping.items()
        if source and str(source) not in source_names
    ]
    selected = [str(source) for source in mapping.values() if source]
    duplicates = sorted({source for source in selected if selected.count(source) > 1})
    if duplicates:
        invalid.append("Một cột nguồn đang được ánh xạ nhiều lần: " + ", ".join(duplicates))
    return not missing and not invalid, missing, invalid


def apply_column_mapping(frame, mapping: Mapping[str, str | None]):
    valid, missing, invalid = validate_column_mapping(mapping, list(frame.columns))
    if missing or invalid:
        detail = []
        if missing:
            detail.append("Thiếu trường bắt buộc: " + ", ".join(missing))
        if invalid:
            detail.extend(invalid)
        raise ColumnMappingError("; ".join(detail))

    rename_map = {
        str(source): field
        for field, source in mapping.items()
        if source and str(source) in frame.columns
    }
    selected_sources = set(rename_map)
    for source, target in rename_map.items():
        if target in frame.columns and target != source and target not in selected_sources:
            raise ColumnMappingError(
                f"Không thể ánh xạ '{source}' thành '{target}' vì file đã có cột '{target}'. "
                "Hãy chọn lại mapping để tránh tạo hai cột chuẩn trùng tên."
            )
    result = frame.copy(deep=True).rename(columns=rename_map)
    if result.columns.duplicated().any():
        duplicates = result.columns[result.columns.duplicated()].astype(str).tolist()
        raise ColumnMappingError("Column mapping tạo tên cột trùng: " + ", ".join(duplicates))
    return result
