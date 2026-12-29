from __future__ import annotations

from typing import Any

import streamlit as st

from src.services.analytics_service import AnalyticsDataError, AnalyticsService
from src.ui.components import empty_state


FORECAST_DATASET_KEY = "forecast_dataset_id"
FORECAST_PROCESSING_KEY = "forecast_processing_id"
FORECAST_RESULT_KEY = "forecast_last_experiment"
FORECAST_RESULT_SOURCE_KEY = "forecast_last_source"
FORECAST_RESULT_SIGNATURE_KEY = "forecast_last_signature"


def _go_to_data_management() -> None:
    st.session_state.active_page = "data_management"


def _go_to_forecasting() -> None:
    st.session_state.active_page = "forecasting"


def render_forecast_source_selector() -> tuple[AnalyticsService, Any, str, str] | None:
    """Select one dataset and one successful Processing ID for both forecast pages."""
    storage = st.session_state.get("storage_backend")
    if storage is None:
        st.error("Storage chưa sẵn sàng. Hãy kiểm tra cấu hình Local Storage hoặc SQL Server.")
        return None

    try:
        service = AnalyticsService(storage)
        datasets = service.list_datasets()
        if not datasets:
            empty_state(
                "No dataset available",
                "Upload a sales file and complete ETL successfully in Data Management before forecasting.",
                "▤",
            )
            st.button(
                "Open Data Management",
                key="forecast_open_data_management",
                type="primary",
                on_click=_go_to_data_management,
            )
            return None

        names = {
            str(item["id"]): str(item.get("name") or item.get("original_filename") or item["id"])
            for item in datasets
        }
        dataset_ids = list(names)
        active_id = str(st.session_state.get("active_dataset_id") or "")
        selected_dataset = st.session_state.get(FORECAST_DATASET_KEY)
        if selected_dataset not in dataset_ids:
            selected_dataset = active_id if active_id in dataset_ids else dataset_ids[0]
            st.session_state[FORECAST_DATASET_KEY] = selected_dataset

        dataset_id = st.selectbox(
            "Dataset",
            dataset_ids,
            format_func=lambda value: names[value],
            key=FORECAST_DATASET_KEY,
        )
        st.session_state.active_dataset_id = dataset_id

        runs = service.list_successful_runs(dataset_id)
        if not runs:
            st.warning(
                "Dataset chưa có ETL run SUCCEEDED. Hãy quay lại Data Management để kiểm tra validation và chạy ETL."
            )
            st.button(
                "Back to Data Management",
                key="forecast_back_to_data_management",
                on_click=_go_to_data_management,
            )
            return None

        run_map = {str(run["processing_id"]): run for run in runs}
        processing_ids = list(run_map)
        selected_processing = st.session_state.get(FORECAST_PROCESSING_KEY)
        if selected_processing not in processing_ids:
            selected_processing = processing_ids[0]
            st.session_state[FORECAST_PROCESSING_KEY] = selected_processing

        def _run_label(processing_id: str) -> str:
            run = run_map[processing_id]
            timestamp = run.get("completed_at") or run.get("started_at") or "Timestamp unavailable"
            return f"{timestamp} · {processing_id}"

        processing_id = st.selectbox(
            "Successful ETL Processing ID",
            processing_ids,
            format_func=_run_label,
            key=FORECAST_PROCESSING_KEY,
        )
        loaded = service.load_processed_data(dataset_id, processing_id)
        run = loaded.processing_run
        st.caption(
            f"Dataset: {names[dataset_id]} · Processing ID: {processing_id} · "
            f"ETL completed: {run.get('completed_at') or run.get('started_at') or 'N/A'}"
        )
        for warning in loaded.warnings:
            st.warning(warning)
        st.info(
            "Forecasting uses the complete monthly history from this successful Processing ID. "
            "The date and dimension filters on Sales Analytics are not applied to this time series."
        )
        return service, loaded, dataset_id, processing_id
    except AnalyticsDataError as exc:
        st.error(f"Không thể tải Processed Data: {exc}")
    except Exception as exc:
        st.error(f"Không thể chuẩn bị nguồn dữ liệu forecasting: {type(exc).__name__}: {exc}")
    return None


def current_forecast_source() -> tuple[str, str] | None:
    dataset_id = st.session_state.get(FORECAST_DATASET_KEY)
    processing_id = st.session_state.get(FORECAST_PROCESSING_KEY)
    if dataset_id and processing_id:
        return str(dataset_id), str(processing_id)
    return None


def result_matches_current_source(result_source: Any) -> bool:
    current = current_forecast_source()
    return current is not None and tuple(result_source or ()) == current


def dataframe_csv_bytes(frame) -> bytes:
    """Encode a download table with BOM for reliable spreadsheet opening."""
    return frame.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")
