from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from src.data.date_parser import ambiguous_date_mask, parse_date_series
from src.data.mapping import REQUIRED_FIELDS, validate_column_mapping

SEVERITY_TO_CATEGORY = {
    "Critical Error": "Data Errors",
    "Warning": "Business Warnings",
    "Informational": "Informational Issues",
}


@dataclass
class QualityIssue:
    name: str
    severity: str
    count: int
    percentage: float
    examples: list[dict[str, Any]]
    recommendation: str
    description: str
    category: str = "Data Errors"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DataQualityReport:
    row_count: int
    column_count: int
    issues: list[QualityIssue]
    missing_required_fields: list[str]
    mapping_errors: list[str]

    @property
    def critical_count(self) -> int:
        return sum(issue.count for issue in self.issues if issue.severity == "Critical Error")

    @property
    def warning_count(self) -> int:
        return sum(issue.count for issue in self.issues if issue.severity == "Warning")

    @property
    def informational_count(self) -> int:
        return sum(issue.count for issue in self.issues if issue.severity == "Informational")

    @property
    def data_error_count(self) -> int:
        return sum(issue.count for issue in self.issues if issue.category == "Data Errors")

    @property
    def business_warning_count(self) -> int:
        return sum(issue.count for issue in self.issues if issue.category == "Business Warnings")

    @property
    def informational_issue_count(self) -> int:
        return sum(issue.count for issue in self.issues if issue.category == "Informational Issues")

    @property
    def can_process(self) -> bool:
        return not self.missing_required_fields and not self.mapping_errors and self.row_count > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": self.row_count,
            "column_count": self.column_count,
            "critical_count": self.critical_count,
            "warning_count": self.warning_count,
            "informational_count": self.informational_count,
            "data_error_count": self.data_error_count,
            "business_warning_count": self.business_warning_count,
            "informational_issue_count": self.informational_issue_count,
            "missing_required_fields": self.missing_required_fields,
            "mapping_errors": self.mapping_errors,
            "issues": [issue.to_dict() for issue in self.issues],
            "can_process": self.can_process,
        }


def _examples(
    frame: pd.DataFrame, mask: pd.Series, columns: list[str] | None = None
) -> list[dict[str, Any]]:
    selected = frame.loc[mask.fillna(False)]
    if columns:
        selected = selected[[column for column in columns if column in selected.columns]]
    selected = selected.head(5).copy()
    selected.insert(
        0,
        "_row",
        [int(index) + 2 if isinstance(index, int) else str(index) for index in selected.index],
    )
    return selected.astype(object).where(pd.notna(selected), None).to_dict(orient="records")


def validate_dataframe(
    frame: pd.DataFrame,
    mapping: dict[str, str | None] | None = None,
    *,
    dayfirst: bool = True,
    cancelled_invoice_prefixes: tuple[str, ...] = ("C",),
) -> DataQualityReport:
    n_rows, n_cols = frame.shape
    issues: list[QualityIssue] = []
    mapping = mapping or {
        field: field if field in frame.columns else None for field in REQUIRED_FIELDS
    }
    _, missing, mapping_errors = validate_column_mapping(mapping, list(frame.columns))

    def add(
        name: str,
        severity: str,
        mask: pd.Series,
        recommendation: str,
        description: str,
        sample_cols: list[str] | None = None,
    ) -> None:
        count = int(mask.fillna(False).sum())
        if count:
            issues.append(
                QualityIssue(
                    name=name,
                    severity=severity,
                    category=SEVERITY_TO_CATEGORY[severity],
                    count=count,
                    percentage=round(count / max(n_rows, 1) * 100, 2),
                    examples=_examples(frame, mask, sample_cols),
                    recommendation=recommendation,
                    description=description,
                )
            )

    if n_rows == 0:
        issues.append(
            QualityIssue(
                name="Empty dataset",
                severity="Critical Error",
                category="Data Errors",
                count=0,
                percentage=0.0,
                examples=[],
                recommendation="Chọn file hoặc worksheet có ít nhất một dòng dữ liệu.",
                description="Dataset không có bản ghi để xử lý.",
            )
        )

    if "InvoiceNo" in frame.columns:
        invoice = frame["InvoiceNo"].astype("string").str.strip()
        missing_invoice = invoice.isna() | invoice.eq("")
        add(
            "Missing InvoiceNo",
            "Critical Error",
            missing_invoice,
            "Bổ sung mã hóa đơn hợp lệ trước khi tính số đơn hàng hoặc phân nhóm giao dịch.",
            "Bản ghi không có mã hóa đơn.",
            ["InvoiceNo"],
        )

    for field in REQUIRED_FIELDS:
        if field == "InvoiceNo" or field not in frame.columns:
            continue
        mask = frame[field].isna() | frame[field].astype("string").str.strip().eq("")
        add(
            f"Missing values – {field}",
            "Critical Error",
            mask,
            "Bổ sung giá trị hoặc xem xét loại bản ghi thiếu trường bắt buộc.",
            f"Trường bắt buộc {field} đang thiếu dữ liệu.",
            [field],
        )

    for field in frame.columns:
        if field in REQUIRED_FIELDS:
            continue
        mask = frame[field].isna() | frame[field].astype("string").str.strip().eq("")
        add(
            f"Missing values – {field}",
            "Warning",
            mask,
            "Có thể giữ NULL hoặc điền Unknown cho trường tùy chọn.",
            f"Trường tùy chọn {field} có giá trị thiếu.",
            [field],
        )

    add(
        "Duplicate records",
        "Warning",
        frame.duplicated(keep="first"),
        "Kiểm tra các dòng trùng hoàn toàn; chỉ loại bản sao trong Processed Data khi đã xác nhận.",
        "Các dòng có toàn bộ giá trị giống nhau.",
    )

    line_keys = [
        column
        for column in ("InvoiceNo", "InvoiceDate", "StockCode", "Product", "Quantity", "UnitPrice")
        if column in frame.columns
    ]
    if "StockCode" in line_keys and "Product" in line_keys:
        line_keys.remove("Product")
    if len(line_keys) >= 4 and "InvoiceNo" in line_keys:
        add(
            "Duplicate invoice lines",
            "Warning",
            frame.duplicated(subset=line_keys, keep="first"),
            "Đối chiếu hóa đơn và mã sản phẩm; không tự động xóa vì các dòng giống nhau có thể hợp lệ.",
            "Các dòng trùng theo hóa đơn, ngày, mặt hàng, số lượng và đơn giá.",
            line_keys,
        )

    if "InvoiceDate" in frame.columns:
        parsed = parse_date_series(frame["InvoiceDate"], dayfirst=dayfirst)
        original_present = frame["InvoiceDate"].notna() & frame["InvoiceDate"].astype("string").str.strip().ne("")
        add(
            "Invalid InvoiceDate",
            "Critical Error",
            original_present & parsed.isna(),
            "Kiểm tra định dạng ngày và lựa chọn day-first hoặc month-first.",
            "Ngày giao dịch không parse được theo quy tắc ngày đã chọn.",
            ["InvoiceDate"],
        )
        ambiguous = ambiguous_date_mask(frame["InvoiceDate"])
        add(
            "Ambiguous InvoiceDate",
            "Warning",
            ambiguous,
            "Xác nhận quy ước ngày của nguồn dữ liệu; lựa chọn hiện tại được lưu trong ETL run.",
            "Giá trị ngày có thể được hiểu theo cả D/M và M/D.",
            ["InvoiceDate"],
        )

    numeric_values: dict[str, pd.Series] = {}
    for field, issue_name in (
        ("Quantity", "Invalid Quantity"),
        ("UnitPrice", "Invalid UnitPrice"),
    ):
        if field not in frame.columns:
            continue
        raw_present = frame[field].notna() & frame[field].astype("string").str.strip().ne("")
        numeric = pd.to_numeric(frame[field], errors="coerce")
        numeric_values[field] = numeric
        add(
            issue_name,
            "Critical Error",
            raw_present & numeric.isna(),
            "Chuẩn hóa dấu thập phân và ký tự tiền tệ; kiểm tra các giá trị không phải số.",
            f"{field} chứa giá trị không thể chuyển thành số.",
            [field],
        )

    if "Quantity" in numeric_values:
        quantity = numeric_values["Quantity"]
        add(
            "Negative Quantity / possible return or adjustment",
            "Informational",
            quantity < 0,
            "Không coi Quantity âm là lỗi hoặc Return đã xác nhận nếu thiếu bằng chứng nghiệp vụ.",
            "Quantity âm có thể là hàng trả, hủy hoặc bút toán điều chỉnh.",
            ["Quantity"],
        )
        add(
            "Zero Quantity",
            "Warning",
            quantity.eq(0),
            "Xác minh giao dịch; Quantity bằng 0 có thể là dòng không có tác động số lượng.",
            "Giao dịch có số lượng bằng 0.",
            ["Quantity"],
        )

    if "UnitPrice" in numeric_values:
        add(
            "Negative UnitPrice",
            "Critical Error",
            numeric_values["UnitPrice"] < 0,
            "Kiểm tra dữ liệu nguồn; đơn giá âm không được xem là giá bán hợp lệ mặc định.",
            "Đơn giá âm cần xác minh nghiệp vụ.",
            ["UnitPrice"],
        )

    if "InvoiceNo" in frame.columns:
        invoice = frame["InvoiceNo"].astype("string").str.strip().str.upper()
        prefixes = tuple(prefix.strip().upper() for prefix in cancelled_invoice_prefixes if prefix.strip())
        cancelled = pd.Series(False, index=frame.index, dtype=bool)
        for prefix in prefixes:
            cancelled |= invoice.str.startswith(prefix, na=False)
        add(
            "Cancelled invoices",
            "Warning",
            cancelled,
            "Áp dụng quy tắc tiền tố phù hợp với nguồn dữ liệu; giữ Raw Data và ghi cờ IsCancelled.",
            f"InvoiceNo bắt đầu bằng một trong các tiền tố: {', '.join(prefixes) or '(none)'}.",
            ["InvoiceNo"],
        )

    for field in ("Quantity", "UnitPrice"):
        if field not in numeric_values:
            continue
        numeric = numeric_values[field].dropna()
        if len(numeric) >= 4:
            q1, q3 = numeric.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                values = numeric_values[field]
                outlier = values.lt(q1 - 1.5 * iqr) | values.gt(q3 + 1.5 * iqr)
                add(
                    f"Potential outliers – {field}",
                    "Warning",
                    outlier,
                    "Chỉ đánh dấu và xem xét theo nghiệp vụ; không tự động xóa outlier.",
                    f"Giá trị nằm ngoài khoảng IQR [{q1 - 1.5 * iqr:.4g}, {q3 + 1.5 * iqr:.4g}].",
                    [field],
                )

    return DataQualityReport(
        row_count=n_rows,
        column_count=n_cols,
        issues=issues,
        missing_required_fields=missing,
        mapping_errors=mapping_errors,
    )
