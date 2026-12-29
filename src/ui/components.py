from __future__ import annotations

from contextlib import contextmanager
from datetime import date, timedelta
from html import escape
from typing import Iterator

import streamlit as st

from src.ui.state import get_active_dataset, set_page_error, set_page_status


def page_header(eyebrow: str, title: str, description: str) -> None:
    dataset = get_active_dataset(st.session_state)
    dataset_name = escape(str(dataset.get("name", "Unnamed dataset"))) if dataset else "No dataset selected"
    dataset_class = "dataset-chip connected" if dataset else "dataset-chip empty"
    dataset_status = "Connected" if dataset else "Awaiting data"
    st.markdown(
        f"""
        <div class="page-topline">
          <div>
            <div class="eyebrow">{eyebrow}</div>
            <h1 class="page-title">{title}</h1>
            <p class="page-description">{description}</p>
          </div>
          <div class="page-context">
            <div class="context-label">CURRENT DATASET</div>
            <div class="{dataset_class}"><span class="context-dot"></span>{dataset_name}</div>
            <div class="context-status">{dataset_status}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title: str, description: str | None = None) -> None:
    subtitle = f"<div class='section-subtitle'>{description}</div>" if description else ""
    st.markdown(f"<div class='section-heading'>{title}</div>{subtitle}", unsafe_allow_html=True)


def empty_state(title: str, description: str, icon: str = "▤", compact: bool = False) -> None:
    css_class = " empty-state-compact" if compact else ""
    st.markdown(
        f"""
        <div class="empty-state{css_class}">
          <div class="empty-state-icon">{icon}</div>
          <div class="empty-state-title">{title}</div>
          <div class="empty-state-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_placeholder(label: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
          <div class="metric-label">{label}</div>
          <div class="metric-value">—</div>
          <div class="metric-note">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def feature_card(icon: str, title: str, description: str, status: str = "Planned") -> None:
    st.markdown(
        f"""
        <div class="feature-card">
          <div class="feature-icon">{icon}</div>
          <div class="feature-title">{title}</div>
          <div class="feature-description">{description}</div>
          <div class="feature-status">{status}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def dataset_required() -> None:
    st.info("Chưa có dataset đang hoạt động. Hãy mở Data Management để chuẩn bị dữ liệu trước khi phân tích.", icon="ℹ️")


def render_shared_filters() -> None:
    """Render persistent common filter controls on all analysis screens."""
    dataset = get_active_dataset(st.session_state)
    enabled = dataset is not None
    options = (dataset or {}).get("filter_options", {})
    categories = ["All categories", *map(str, options.get("categories", []))]
    products = ["All products", *map(str, options.get("products", []))]
    regions = ["All regions", *map(str, options.get("regions", []))]

    def keep_valid(key: str, valid: list[str], default: str) -> None:
        if st.session_state.get(key) not in valid:
            st.session_state[key] = default

    keep_valid("filter_category", categories, categories[0])
    keep_valid("filter_product", products, products[0])
    keep_valid("filter_region", regions, regions[0])

    with st.container(border=True):
        st.markdown("<div class='filter-bar-title'>SHARED ANALYSIS FILTERS</div>", unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns([1.35, 1, 1, 1])
        with c1:
            st.selectbox(
                "Date range",
                ["All available dates", "Last 30 days", "Last 90 days", "Custom range"],
                key="filter_date_preset",
                disabled=not enabled,
                help="The date range is shared across analysis screens.",
            )
        with c2:
            st.selectbox("Category", categories, key="filter_category", disabled=(not enabled or len(categories) == 1))
        with c3:
            st.selectbox("Product", products, key="filter_product", disabled=(not enabled or len(products) == 1))
        with c4:
            st.selectbox("Region", regions, key="filter_region", disabled=(not enabled or len(regions) == 1))
        if enabled and st.session_state.filter_date_preset == "Custom range":
            end = date.today()
            st.date_input("Custom date range", value=(end - timedelta(days=30), end), key="filter_custom_date_range")
        if not enabled:
            st.caption("Filters persist between page visits and become available when a dataset is connected.")


def render_page_feedback(page_id: str) -> None:
    status = st.session_state.get("page_status", {}).get(page_id, "idle")
    if status == "loading":
        render_loading_state("Đang xử lý yêu cầu…")
    elif status == "error":
        message = st.session_state.get("page_errors", {}).get(page_id, "Đã xảy ra lỗi không xác định.")
        render_error_state("Không thể hoàn thành thao tác", message)


@contextmanager
def page_loading(page_id: str, message: str = "Đang xử lý dữ liệu…") -> Iterator[None]:
    """Shared loading-state wrapper for future page actions."""
    set_page_error(st.session_state, page_id, None)
    set_page_status(st.session_state, page_id, "loading")
    try:
        with st.spinner(message):
            yield
        set_page_status(st.session_state, page_id, "ready")
    except Exception as exc:
        set_page_error(st.session_state, page_id, str(exc))
        raise


def render_error_state(title: str, message: str, details: str | None = None) -> None:
    st.error(f"{title}: {message}", icon="⚠️")
    if details:
        with st.expander("Technical details"):
            st.code(details)


def render_loading_state(message: str = "Đang tải dữ liệu…") -> None:
    st.info(message, icon="⏳")
