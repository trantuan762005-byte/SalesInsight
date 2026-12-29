from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data.cleaner import CleaningConfig, clean_and_transform
from src.data.exceptions import DataIngestionError, StorageError
from src.data.loader import detect_delimiter, detect_encoding, excel_sheet_names, load_uploaded_file
from src.data.mapping import REQUIRED_FIELDS, STANDARD_FIELDS, apply_column_mapping, suggest_column_mapping, validate_column_mapping
from src.data.validation import validate_dataframe
from src.services.dataset_service import create_dataset
from src.services.etl_service import run_etl
from src.ui.components import empty_state, page_header, render_page_feedback, section_heading


def _get_storage():
    storage = st.session_state.get("storage_backend")
    if storage is None:
        raise StorageError("Storage backend chưa được khởi tạo. Kiểm tra cấu hình STORAGE_MODE.")
    return storage


def _refresh_dataset_list(storage) -> None:
    st.session_state.datasets = storage.list_datasets()
    active_id = st.session_state.get("active_dataset_id")
    if active_id and not any(str(item["id"]) == str(active_id) for item in st.session_state.datasets):
        st.session_state.active_dataset_id = None


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} GB"


def _quality_report_ui(report) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Critical issue flags", report.critical_count)
    c2.metric("Warning flags", report.warning_count)
    c3.metric("Informational flags", report.informational_count)
    if not report.issues:
        st.success("Không phát hiện vấn đề dữ liệu trong các quy tắc hiện tại.")
        return
    details = pd.DataFrame([
        {"Issue": item.name, "Severity": item.severity, "Affected rows": item.count,
         "Rate (%)": item.percentage, "Recommendation": item.recommendation}
        for item in report.issues
    ])
    st.dataframe(details, use_container_width=True, hide_index=True)
    counts = details.groupby("Severity", as_index=False)["Affected rows"].sum()
    fig = px.bar(counts, x="Severity", y="Affected rows", color="Severity", title="Data quality issues by severity")
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=45, b=10), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("View issue examples and recommendations"):
        for issue in report.issues:
            st.markdown(f"**{issue.name}** · {issue.severity} · {issue.count:,} rows ({issue.percentage:.2f}%)")
            st.caption(issue.recommendation)
            if issue.examples:
                st.dataframe(pd.DataFrame(issue.examples), use_container_width=True, hide_index=True)


def _render_dataset_library(storage) -> None:
    section_heading("Dataset library", "Mỗi file được lưu thành một dataset riêng; Raw Data không bị ghi đè.")
    datasets = st.session_state.get("datasets", [])
    if not datasets:
        empty_state("No datasets yet", "Upload a CSV, XLSX, or XLS file below to create your first dataset.", "▤", True)
        return
    display = pd.DataFrame([
        {"Dataset": item.get("name"), "Source file": item.get("original_filename"),
         "Type": item.get("file_type"), "Rows": item.get("row_count"),
         "Columns": item.get("column_count"), "Size": _format_bytes(int(item.get("file_size_bytes", 0))),
         "Status": item.get("status")}
        for item in datasets
    ])
    st.dataframe(display, use_container_width=True, hide_index=True)
    names = {str(item["id"]): item.get("name", item["id"]) for item in datasets}
    ids = list(names)
    current = st.session_state.get("active_dataset_id")
    current = str(current) if current is not None else None
    selected = st.selectbox(
        "Active dataset", ids, index=ids.index(current) if current in ids else 0,
        format_func=lambda value: names[value], key="dataset_library_selection",
    )
    if st.button("Activate selected dataset", key="activate_dataset", type="primary"):
        st.session_state.active_dataset_id = selected
        st.success(f"Dataset đang hoạt động: {names[selected]}")
        st.rerun()


def _mapping_editor(columns: list[str], suggested: dict[str, str | None], prefix: str) -> dict[str, str | None]:
    options = [None, *columns]
    mapping: dict[str, str | None] = {}
    required_set = set(REQUIRED_FIELDS)
    st.caption("Trường bắt buộc: InvoiceNo, InvoiceDate, Quantity, UnitPrice. Các trường còn lại là tùy chọn.")
    cols = st.columns(2)
    for index, field in enumerate(STANDARD_FIELDS):
        with cols[index % 2]:
            default_value = suggested.get(field)
            default_index = options.index(default_value) if default_value in options else 0
            mapping[field] = st.selectbox(
                f"{field}{' *' if field in required_set else ''}",
                options=options,
                index=default_index,
                key=f"{prefix}_map_{field}",
                format_func=lambda item: "— Not mapped —" if item is None else str(item),
            )
    if st.button("Validate column mapping", key=f"{prefix}_validate_mapping"):
        valid, missing, errors = validate_column_mapping(mapping, columns)
        if valid:
            st.success("Column mapping hợp lệ.")
        else:
            if missing:
                st.error("Thiếu trường bắt buộc: " + ", ".join(missing))
            for error in errors:
                st.error(error)
    return mapping


def _render_upload(storage) -> None:
    section_heading("Upload dataset", "Hỗ trợ CSV, Excel XLSX và Excel XLS (cần xlrd).")
    uploaded = st.file_uploader("Choose a sales data file", type=["csv", "xlsx", "xls"], key="sales_dataset_uploader")
    if uploaded is None:
        empty_state("Waiting for a file", "Chọn CSV/XLSX/XLS để xem preview, nhận diện encoding/delimiter và ánh xạ cột trước khi lưu.", "⇧", True)
        return

    raw_bytes = uploaded.getvalue()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    filename = uploaded.name
    extension = Path(filename).suffix.lower()
    if st.session_state.get("upload_preview_digest") != digest:
        st.session_state.upload_preview_digest = digest
        st.session_state.upload_dataset_name = Path(filename).stem
        st.session_state.pop("upload_preview_cache", None)
    st.caption(f"File: {filename} · Size: {_format_bytes(len(raw_bytes))} · SHA-256: {digest[:12]}…")

    sheet_name = None
    if extension in {".xlsx", ".xls"}:
        try:
            sheets = excel_sheet_names(raw_bytes, filename)
        except DataIngestionError as exc:
            st.error(str(exc))
            return
        sheet_name = st.selectbox("Excel worksheet", sheets, key=f"sheet_{digest[:10]}")

    encoding = None
    delimiter = None
    if extension == ".csv":
        detected_encoding = detect_encoding(raw_bytes)
        decoded = raw_bytes[:250_000].decode(detected_encoding, errors="replace")
        detected_delimiter = detect_delimiter(decoded)
        c1, c2 = st.columns(2)
        with c1:
            encoding_choice = st.selectbox(
                f"CSV encoding (detected: {detected_encoding})",
                ["Auto", "utf-8-sig", "utf-8", "cp1252", "latin1", "utf-16"],
                key=f"encoding_{digest[:10]}",
            )
        with c2:
            delimiter_options = {"Auto": None, "Comma (,)": ",", "Semicolon (;)": ";", "Tab": "\t", "Pipe (|)": "|"}
            delimiter_label = st.selectbox(
                f"Delimiter (detected: {repr(detected_delimiter)})",
                list(delimiter_options), key=f"delimiter_{digest[:10]}",
            )
        encoding = None if encoding_choice == "Auto" else encoding_choice
        delimiter = delimiter_options[delimiter_label]

    cache_key = (digest, sheet_name, encoding, delimiter)
    cached = st.session_state.get("upload_preview_cache")
    if cached is None or cached.get("key") != cache_key:
        try:
            loaded = load_uploaded_file(filename, raw_bytes, sheet_name=sheet_name, encoding=encoding, delimiter=delimiter)
            cached = {"key": cache_key, "loaded": loaded}
            st.session_state.upload_preview_cache = cached
        except DataIngestionError as exc:
            st.error(str(exc))
            return
    loaded = cached["loaded"]

    st.markdown("#### Data preview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{loaded.frame.shape[0]:,}")
    c2.metric("Columns", f"{loaded.frame.shape[1]:,}")
    c3.metric("File size", _format_bytes(loaded.file_size_bytes))
    if loaded.encoding:
        st.caption(f"Encoding: {loaded.encoding} · Delimiter: {repr(loaded.delimiter)}")
    if loaded.sheet_names:
        st.caption(f"Worksheets: {', '.join(loaded.sheet_names)} · Selected: {loaded.sheet_name}")
    st.dataframe(loaded.frame.head(100), use_container_width=True, hide_index=True)

    suggested = suggest_column_mapping(list(loaded.frame.columns))
    st.markdown("#### Column mapping")
    mapping = _mapping_editor([str(col) for col in loaded.frame.columns], suggested, f"upload_{digest[:8]}")
    valid, missing, errors = validate_column_mapping(mapping, [str(col) for col in loaded.frame.columns])
    if missing:
        st.warning("Mapping còn thiếu: " + ", ".join(missing))
    for error in errors:
        st.error(error)

    st.markdown("#### Save dataset")
    name = st.text_input("Dataset name", key="upload_dataset_name")
    if st.button("Save raw dataset", type="primary", disabled=not name.strip(), key="save_raw_dataset"):
        try:
            metadata, _ = create_dataset(
                storage, name=name, filename=filename, raw_bytes=raw_bytes,
                sheet_name=sheet_name, encoding=encoding, delimiter=delimiter,
            )
            storage.update_dataset_mapping(metadata["id"], mapping, sheet_name)
            st.session_state.active_dataset_id = metadata["id"]
            _refresh_dataset_list(storage)
            st.success(f"Đã lưu dataset '{metadata['name']}' và giữ nguyên Raw Data.")
            st.rerun()
        except Exception as exc:
            st.error(f"Không thể lưu dataset: {exc}")


def _render_active_dataset(storage) -> None:
    dataset_id = st.session_state.get("active_dataset_id")
    if not dataset_id:
        return
    try:
        metadata = storage.get_dataset(dataset_id)
        cache_key = (
            dataset_id, metadata.get("updated_at"), metadata.get("sheet_name"),
            metadata.get("encoding"), metadata.get("delimiter"),
        )
        cache = st.session_state.get("active_dataset_frame_cache")
        if cache is not None and cache.get("key") == cache_key:
            loaded = cache["loaded"]
        else:
            raw_bytes = storage.read_raw_bytes(dataset_id)
            loaded = load_uploaded_file(
                metadata["original_filename"], raw_bytes,
                sheet_name=metadata.get("sheet_name"),
                encoding=metadata.get("encoding"), delimiter=metadata.get("delimiter"),
            )
            st.session_state.active_dataset_frame_cache = {"key": cache_key, "loaded": loaded}
    except Exception as exc:
        st.error(f"Không thể đọc dataset đang chọn: {exc}")
        return

    section_heading(
        f"Active dataset · {metadata['name']}",
        f"{metadata['original_filename']} · {_format_bytes(metadata['file_size_bytes'])} · {metadata['row_count']:,} rows × {metadata['column_count']:,} columns",
    )
    with st.expander("Raw data preview", expanded=False):
        st.caption("Raw Data được đọc từ file gốc đã lưu; thao tác ETL không ghi đè file này.")
        st.dataframe(loaded.frame.head(100), use_container_width=True, hide_index=True)

    st.markdown("#### Column mapping")
    current_mapping = metadata.get("column_mapping") or suggest_column_mapping(list(loaded.frame.columns))
    mapping = _mapping_editor([str(col) for col in loaded.frame.columns], current_mapping, f"saved_{dataset_id[:8]}")
    if st.button("Save mapping", key=f"save_mapping_{dataset_id}"):
        valid, missing, errors = validate_column_mapping(mapping, [str(col) for col in loaded.frame.columns])
        if valid:
            storage.update_dataset_mapping(dataset_id, mapping, metadata.get("sheet_name"))
            st.success("Đã lưu column mapping.")
            st.rerun()
        else:
            st.error("Mapping chưa hợp lệ. Missing: " + ", ".join(missing) + (". " + "; ".join(errors) if errors else ""))

    valid, missing, errors = validate_column_mapping(mapping, [str(col) for col in loaded.frame.columns])
    if not valid:
        st.warning("Cần lưu mapping hợp lệ trước khi tạo Data Quality Report hoặc chạy ETL.")
        return

    section_heading("Validation preferences", "Các thiết lập ngày và tiền tố hủy được dùng nhất quán cho Data Quality và ETL.")
    date_order_choice = st.radio(
        "Date interpretation",
        ["dayfirst", "monthfirst"],
        format_func=lambda value: "Day-first (DD/MM/YYYY)" if value == "dayfirst" else "Month-first (MM/DD/YYYY)",
        horizontal=True,
        key="clean_date_order",
    )
    dayfirst = date_order_choice == "dayfirst"
    ambiguous_date_policy = st.selectbox(
        "Ambiguous date policy",
        ["warn_use_preference", "reject_ambiguous"],
        format_func=lambda value: "Use selected order and show warning" if value == "warn_use_preference" else "Reject ambiguous dates",
        key="clean_ambiguous_date_policy",
    )
    cancelled_prefix_text = st.text_input(
        "Cancelled invoice prefixes",
        value="C",
        help="Comma-separated source convention, e.g. C, VOID. This is not universal.",
        key="clean_cancelled_prefixes",
    )
    cancelled_prefixes = tuple(part.strip() for part in cancelled_prefix_text.split(",") if part.strip())

    try:
        quality_signature = hashlib.sha256(json.dumps(
            {"mapping": mapping, "dayfirst": dayfirst, "ambiguous_date_policy": ambiguous_date_policy,
             "cancelled_invoice_prefixes": cancelled_prefixes},
            sort_keys=True, ensure_ascii=False
        ).encode("utf-8")).hexdigest()
        quality_cache_key = (dataset_id, metadata.get("updated_at"), quality_signature)
        quality_cache = st.session_state.get("dataset_quality_cache")
        if quality_cache is not None and quality_cache.get("key") == quality_cache_key:
            mapped, quality = quality_cache["mapped"], quality_cache["quality"]
        else:
            mapped = apply_column_mapping(loaded.frame, mapping)
            identity_mapping = {field: field if field in mapped.columns else None for field in mapping}
            quality = validate_dataframe(
                mapped,
                identity_mapping,
                dayfirst=dayfirst,
                cancelled_invoice_prefixes=cancelled_prefixes,
            )
            st.session_state.dataset_quality_cache = {"key": quality_cache_key, "mapped": mapped, "quality": quality}
    except Exception as exc:
        st.error(f"Không thể đánh giá chất lượng dữ liệu: {exc}")
        return

    section_heading("Data quality report", "Cảnh báo không tự động xóa dữ liệu. Hãy kiểm tra ví dụ và quy tắc xử lý.")
    _quality_report_ui(quality)

    section_heading("Cleaning configuration", "Các tùy chọn chỉ áp dụng cho bản processed; Raw Data luôn được giữ nguyên.")
    c1, c2 = st.columns(2)
    with c1:
        drop_duplicates = st.checkbox("Remove exact duplicate rows", value=True, key="clean_duplicates")
        drop_missing = st.checkbox("Drop rows missing required fields", value=True, key="clean_missing")
        drop_dates = st.checkbox("Drop invalid dates", value=True, key="clean_invalid_dates")
        drop_numeric = st.checkbox("Drop invalid numeric values", value=True, key="clean_invalid_numeric")
    with c2:
        drop_negative_price = st.checkbox("Drop negative unit prices", value=True, key="clean_negative_price")
        remove_cancelled = st.checkbox("Exclude cancelled invoices (InvoiceNo starts with C)", value=True, key="clean_cancelled")
        classify_returns = st.checkbox(
            "Confirm returns only when an explicit source return marker exists",
            value=True,
            key="clean_returns",
            help="Negative Quantity without return evidence is classified as UNKNOWN_ADJUSTMENT.",
        )
    return_value_policy = st.selectbox(
        "Return Value calculation",
        ["not_calculated", "explicit_return_marker"],
        format_func=lambda value: (
            "Do not calculate Return Value (safest default)"
            if value == "not_calculated"
            else "Calculate only lines with an explicit source return marker"
        ),
        key="clean_return_value_policy",
        help="Negative Quantity alone is never enough to calculate Return Value.",
    )
    optional_null_policy = st.selectbox(
        "Missing optional text fields", ["keep", "fill_unknown"],
        format_func=lambda value: "Keep NULL values" if value == "keep" else "Fill text fields with Unknown",
        key="clean_optional_nulls",
    )
    outlier_policy = st.selectbox(
        "Outlier policy", ["flag_only", "keep_unflagged"],
        format_func=lambda value: "Flag only – keep records (recommended)" if value == "flag_only" else "Remove flagged outliers",
        key="clean_outlier_policy",
    )
    config = CleaningConfig(
        drop_exact_duplicates=drop_duplicates,
        drop_missing_required=drop_missing,
        drop_invalid_dates=drop_dates,
        drop_invalid_numeric=drop_numeric,
        drop_negative_unit_price=drop_negative_price,
        remove_cancelled_invoices=remove_cancelled,
        classify_returns=classify_returns,
        dayfirst=dayfirst,
        optional_null_policy=optional_null_policy,
        outlier_policy=outlier_policy,
        cancelled_invoice_prefixes=cancelled_prefixes,
        return_value_policy=return_value_policy,
        ambiguous_date_policy=ambiguous_date_policy,
    )

    b1, b2 = st.columns([1, 1])
    with b1:
        preview_clicked = st.button("Preview cleaning", type="secondary", key=f"preview_clean_{dataset_id}")
    with b2:
        run_clicked = st.button("Run ETL and save processed data", type="primary", key=f"run_etl_{dataset_id}")

    preview_signature = hashlib.sha256(
        json.dumps({"mapping": mapping, "config": config.to_dict()}, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    if preview_clicked:
        try:
            before = apply_column_mapping(loaded.frame, mapping)
            after, summary = clean_and_transform(loaded.frame, mapping, config)
            st.session_state[f"clean_preview_{dataset_id}"] = {
                "signature": preview_signature,
                "before": before.head(100), "after": after.head(100), "summary": summary,
            }
        except Exception as exc:
            st.error(f"Preview cleaning thất bại: {exc}")
    preview = st.session_state.get(f"clean_preview_{dataset_id}")
    if preview and preview.get("signature") == preview_signature:
        st.markdown("#### Before / After")
        c1, c2, c3 = st.columns(3)
        c1.metric("Input rows", f"{preview['summary']['input_rows']:,}")
        c2.metric("Processed rows", f"{preview['summary']['output_rows']:,}")
        c3.metric("Removed rows", f"{preview['summary']['dropped_rows']:,}")
        left, right = st.columns(2)
        with left:
            st.caption("Before · first 100 rows")
            st.dataframe(preview["before"], use_container_width=True, hide_index=True)
        with right:
            st.caption("After · first 100 rows")
            st.dataframe(preview["after"], use_container_width=True, hide_index=True)
        with st.expander("Applied cleaning rules and counts"):
            st.json(preview["summary"])

    if run_clicked:
        with st.spinner("Đang chạy ETL pipeline…"):
            run = run_etl(storage, dataset_id, config)
        st.session_state.datasets = storage.list_datasets()
        if run["status"] == "SUCCEEDED":
            st.success(f"ETL hoàn thành · Processing ID: {run['processing_id']}")
            st.json({key: run.get(key) for key in ("input_rows", "output_rows", "dropped_rows", "warning_rows", "duration_seconds", "cleaning_rules", "summary")})
        else:
            st.error(f"ETL thất bại: {run.get('error', 'Unknown error')} · Processing ID: {run['processing_id']}")

    section_heading("Processing history", "Mỗi lần chạy đều lưu thời gian, số dòng, quy tắc và trạng thái.")
    history = storage.list_etl_runs(dataset_id)
    if history:
        history_table = pd.DataFrame([
            {"Processing ID": run.get("processing_id"), "Started at": run.get("started_at"),
             "Status": run.get("status"), "Input rows": run.get("input_rows"),
             "Output rows": run.get("output_rows"), "Dropped rows": run.get("dropped_rows"),
             "Warnings": run.get("warning_rows"), "Duration (s)": run.get("duration_seconds")}
            for run in history
        ])
        st.dataframe(history_table, use_container_width=True, hide_index=True)
        with st.expander("View processing run details"):
            selected_run = st.selectbox("Processing run", [run["processing_id"] for run in history], key=f"history_detail_{dataset_id}")
            st.json(next(run for run in history if run["processing_id"] == selected_run))
    else:
        empty_state("No ETL history", "A processing record will appear after the first ETL execution.", "◷", True)


def render() -> None:
    page_header(
        "WORKSPACE / DATA", "Data management",
        "Manage independent datasets, inspect raw files, map source columns, assess data quality, configure cleaning rules, and execute auditable ETL runs.",
    )
    render_page_feedback("data_management")
    try:
        storage = _get_storage()
        _refresh_dataset_list(storage)
    except Exception as exc:
        st.error(f"Storage backend unavailable: {exc}")
        return

    section = st.radio(
        "Data workspace", ["Dataset Library", "Upload Dataset", "Data Quality & ETL"],
        horizontal=True, label_visibility="collapsed", key="data_management_section",
    )
    if section == "Dataset Library":
        _render_dataset_library(storage)
    elif section == "Upload Dataset":
        _render_upload(storage)
    elif not st.session_state.get("active_dataset_id"):
        empty_state("Select a dataset first", "Open Dataset Library or Upload Dataset to select a dataset before validation and ETL.", "▤")
    else:
        _render_active_dataset(storage)
