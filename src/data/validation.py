from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from src.data.mapping import REQUIRED_FIELDS, validate_column_mapping


@dataclass
class QualityIssue:
    name: str
    severity: str
    count: int
    percentage: float
    examples: list[dict[str, Any]]
    recommendation: str
    description: str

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
    def can_process(self) -> bool:
        return not self.missing_required_fields and not self.mapping_errors and self.row_count > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": self.row_count,
            "column_count": self.column_count,
            "critical_count": self.critical_count,
            "warning_count": self.warning_count,
            "informational_count": self.informational_count,
            "missing_required_fields": self.missing_required_fields,
            "mapping_errors": self.mapping_errors,
            "issues": [issue.to_dict() for issue in self.issues],
            "can_process": self.can_process,
        }


def _examples(frame: pd.DataFrame, mask: pd.Series, columns: list[str] | None = None) -> list[dict[str, Any]]:
    selected = frame.loc[mask.fillna(False)]
    if columns:
        available = [column for column in columns if column in selected.columns]
        selected = selected[available]
    selected = selected.head(5).copy()
    selected.insert(0, "_row", [int(index) + 2 if isinstance(index, int) else str(index) for index in selected.index])
    return selected.astype(object).where(pd.notna(selected), None).to_dict(orient="records")


def validate_dataframe(frame: pd.DataFrame, mapping: dict[str, str | None] | None = None) -> DataQualityReport:
    n_rows, n_cols = frame.shape
    issues: list[QualityIssue] = []
    mapping = mapping or {field: field if field in frame.columns else None for field in REQUIRED_FIELDS}
    _, missing, mapping_errors = validate_column_mapping(mapping, list(frame.columns))

    def add(name: str, severity: str, mask: pd.Series, recommendation: str, description: str, sample_cols: list[str] | None = None):
        count = int(mask.fillna(False).sum())
        if count:
            issues.append(QualityIssue(
                name=name,
                severity=severity,
                count=count,
                percentage=round(count / max(n_rows, 1) * 100, 2),
                examples=_examples(frame, mask, sample_cols),
                recommendation=recommendation,
                description=description,
            ))

    if n_rows == 0:
        issues.append(QualityIssue(
            name="Empty dataset", severity="Critical Error", count=0, percentage=0.0,
            examples=[], recommendation="Chọn file hoặc sheet có ít nhất một dòng dữ liệu.",
            description="Dataset không có bản ghi để xử lý.",
        ))

    for field in REQUIRED_FIELDS:
        if field not in frame.columns:
            continue
        mask = frame[field].isna() | frame[field].astype(str).str.strip().eq("")
        add(f"Missing values – {field}", "Critical Error", mask,
            "Bổ sung giá trị hoặc loại bản ghi thiếu trường bắt buộc sau khi xem preview.",
            f"Trường bắt buộc {field} đang thiếu dữ liệu.", [field])

    for field in frame.columns:
        if field in REQUIRED_FIELDS:
            continue
        mask = frame[field].isna() | frame[field].astype(str).str.strip().eq("")
        add(f"Missing values – {field}", "Warning", mask,
            "Có thể giữ NULL hoặc điền Unknown cho trường văn bản tùy mục đích phân tích.",
            f"Trường tùy chọn {field} có giá trị thiếu.", [field])

    duplicate_mask = frame.duplicated(keep="first")
    add("Duplicate records", "Warning", duplicate_mask,
        "Kiểm tra bản ghi trùng; có thể loại bỏ các dòng lặp hoàn toàn trong bản Cleaned Data.",
        "Các dòng có toàn bộ giá trị giống nhau.")

    if "InvoiceDate" in frame.columns:
        parsed = pd.to_datetime(frame["InvoiceDate"], errors="coerce", dayfirst=True)
        original_present = frame["InvoiceDate"].notna() & frame["InvoiceDate"].astype(str).str.strip().ne("")
        add("Invalid dates", "Critical Error", original_present & parsed.isna(),
            "Kiểm tra định dạng ngày và chọn quy tắc day-first phù hợp; các ngày không thể parse sẽ không vào dữ liệu processed.",
            "Ngày giao dịch không thể chuyển đổi thành datetime.", ["InvoiceDate"])

    for field in ("Quantity", "UnitPrice"):
        if field in frame.columns:
            raw_present = frame[field].notna() & frame[field].astype(str).str.strip().ne("")
            numeric = pd.to_numeric(frame[field], errors="coerce")
            invalid_type = raw_present & numeric.isna()
            add(f"Invalid data type – {field}", "Critical Error", invalid_type,
                "Chuẩn hóa dấu thập phân và ký tự tiền tệ; kiểm tra các giá trị không phải số.",
                f"{field} chứa giá trị không thể chuyển thành số.", [field])
            if field == "Quantity":
                add("Negative quantity / returns", "Informational", numeric < 0,
                    "Giữ lại và phân loại thành RETURN thay vì tự động xóa.",
                    "Quantity âm có thể là nghiệp vụ hoàn trả hàng.", [field])
                add("Zero quantity", "Warning", numeric.eq(0),
                    "Xác minh giao dịch; tùy quy tắc nghiệp vụ có thể loại dòng quantity bằng 0.",
                    "Giao dịch có số lượng bằng 0.", [field])
            else:
                add("Negative unit price", "Critical Error", numeric < 0,
                    "Kiểm tra dữ liệu nguồn; dòng có đơn giá âm bị loại khỏi processed dataset theo mặc định.",
                    "Đơn giá âm không được xem là giá bán hợp lệ.", [field])

    if "InvoiceNo" in frame.columns:
        invoice = frame["InvoiceNo"].astype("string").str.strip()
        missing_invoice = invoice.isna() | invoice.eq("")
        add("Invalid invoice records", "Critical Error", missing_invoice,
            "Bổ sung mã hóa đơn hợp lệ trước khi tính số đơn hàng.",
            "Bản ghi không có InvoiceNo.", ["InvoiceNo"])
        cancelled = invoice.str.upper().str.startswith("C", na=False)
        add("Cancelled invoices", "Informational", cancelled,
            "Mặc định không đưa hóa đơn có mã bắt đầu bằng C vào doanh thu bán hàng; vẫn giữ nguyên Raw Data.",
            "Phát hiện mã hóa đơn có tiền tố C (quy ước thường gặp trong UCI Online Retail).", ["InvoiceNo"])

    for field in ("Quantity", "UnitPrice"):
        if field in frame.columns:
            numeric = pd.to_numeric(frame[field], errors="coerce").dropna()
            if len(numeric) >= 4:
                q1, q3 = numeric.quantile([0.25, 0.75])
                iqr = q3 - q1
                if iqr > 0:
                    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    values = pd.to_numeric(frame[field], errors="coerce")
                    outlier_mask = values.lt(lower) | values.gt(upper)
                    add(f"Potential outliers – {field}", "Warning", outlier_mask,
                        "Chỉ đánh dấu và xem xét theo nghiệp vụ; không tự động xóa outlier.",
                        f"Giá trị ngoài khoảng IQR [{lower:.4g}, {upper:.4g}].", [field])

    return DataQualityReport(
        row_count=n_rows,
        column_count=n_cols,
        issues=issues,
        missing_required_fields=missing,
        mapping_errors=mapping_errors,
    )
