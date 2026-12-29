from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from charset_normalizer import from_bytes

from src.data.exceptions import DataIngestionError

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_UPLOAD_BYTES = 100 * 1024 * 1024


@dataclass
class LoadedFile:
    frame: pd.DataFrame
    filename: str
    file_type: str
    file_size_bytes: int
    encoding: str | None = None
    delimiter: str | None = None
    sheet_name: str | None = None
    sheet_names: list[str] | None = None


def detect_encoding(raw_bytes: bytes) -> str:
    """Detect common CSV encodings, with UTF-8 as a safe final fallback."""
    if not raw_bytes:
        return "utf-8"
    try:
        match = from_bytes(raw_bytes[:250_000]).best()
        if match and match.encoding:
            return match.encoding
    except Exception:
        pass
    try:
        import chardet

        result = chardet.detect(raw_bytes[:250_000])
        if result.get("encoding") and float(result.get("confidence") or 0) >= 0.5:
            return str(result["encoding"])
    except Exception:
        pass
    return "utf-8-sig"


def detect_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:30])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        counts = {candidate: sample.count(candidate) for candidate in (",", ";", "\t", "|")}
        return max(counts, key=counts.get) if max(counts.values(), default=0) else ","


def excel_sheet_names(raw_bytes: bytes, filename: str) -> list[str]:
    extension = Path(filename).suffix.lower()
    engine = "xlrd" if extension == ".xls" else "openpyxl"
    try:
        with pd.ExcelFile(io.BytesIO(raw_bytes), engine=engine) as workbook:
            return list(workbook.sheet_names)
    except ImportError as exc:
        library = "xlrd" if extension == ".xls" else "openpyxl"
        raise DataIngestionError(
            f"Thiếu thư viện {library} để đọc file {extension}. Hãy cài dependencies trong requirements.txt."
        ) from exc
    except Exception as exc:
        raise DataIngestionError(f"Không thể đọc cấu trúc Excel: {exc}") from exc


def load_uploaded_file(
    filename: str,
    raw_bytes: bytes,
    *,
    sheet_name: str | None = None,
    encoding: str | None = None,
    delimiter: str | None = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> LoadedFile:
    """Read CSV/XLSX/XLS bytes into a DataFrame without writing or mutating raw bytes."""
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DataIngestionError(
            f"Định dạng {extension or '(không có phần mở rộng)'} chưa được hỗ trợ. Chỉ nhận CSV, XLSX và XLS."
        )
    if not raw_bytes:
        raise DataIngestionError("File tải lên rỗng.")
    if len(raw_bytes) > max_bytes:
        raise DataIngestionError(f"File vượt giới hạn {max_bytes / (1024 * 1024):.0f} MB.")

    if extension == ".csv":
        chosen_encoding = encoding or detect_encoding(raw_bytes)
        try:
            decoded = raw_bytes.decode(chosen_encoding)
        except (UnicodeDecodeError, LookupError) as exc:
            raise DataIngestionError(f"Không giải mã được CSV với encoding {chosen_encoding}: {exc}") from exc
        chosen_delimiter = delimiter or detect_delimiter(decoded)
        try:
            frame = pd.read_csv(
                io.StringIO(decoded),
                sep=chosen_delimiter,
                low_memory=False,
                on_bad_lines="error",
            )
        except Exception as exc:
            raise DataIngestionError(f"Không thể đọc CSV: {exc}") from exc
        frame.columns = [str(column) for column in frame.columns]
        return LoadedFile(
            frame=frame,
            filename=filename,
            file_type="CSV",
            file_size_bytes=len(raw_bytes),
            encoding=chosen_encoding,
            delimiter=chosen_delimiter,
        )

    engine = "xlrd" if extension == ".xls" else "openpyxl"
    sheet_names = excel_sheet_names(raw_bytes, filename)
    if not sheet_names:
        raise DataIngestionError("Workbook Excel không có sheet dữ liệu.")
    selected_sheet = sheet_name or sheet_names[0]
    if selected_sheet not in sheet_names:
        raise DataIngestionError(
            f"Không tìm thấy sheet '{selected_sheet}'. Các sheet hiện có: {', '.join(sheet_names)}"
        )
    try:
        frame = pd.read_excel(io.BytesIO(raw_bytes), sheet_name=selected_sheet, engine=engine)
    except ImportError as exc:
        library = "xlrd" if extension == ".xls" else "openpyxl"
        raise DataIngestionError(f"Thiếu thư viện {library}: {exc}") from exc
    except Exception as exc:
        raise DataIngestionError(f"Không thể đọc sheet Excel '{selected_sheet}': {exc}") from exc
    frame.columns = [str(column) for column in frame.columns]
    return LoadedFile(
        frame=frame,
        filename=filename,
        file_type="XLS" if extension == ".xls" else "XLSX",
        file_size_bytes=len(raw_bytes),
        sheet_name=selected_sheet,
        sheet_names=sheet_names,
    )
