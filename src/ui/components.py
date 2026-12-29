from __future__ import annotations
import streamlit as st

def page_header(eyebrow: str, title: str, description: str) -> None:
    left, right = st.columns([5, 1.4], vertical_alignment="center")
    with left:
        st.markdown(f"<div class='eyebrow'>{eyebrow}</div>", unsafe_allow_html=True)
        st.markdown(f"<h1 class='page-title'>{title}</h1>", unsafe_allow_html=True)
        st.markdown(f"<p class='page-description'>{description}</p>", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='phase-pill'><span class='phase-dot'></span> PHASE 2 · UI FOUNDATION</div>", unsafe_allow_html=True)

def section_heading(title: str, subtitle: str | None = None) -> None:
    st.markdown(f"<div class='section-heading'>{title}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div class='section-subtitle'>{subtitle}</div>", unsafe_allow_html=True)

def empty_state(title: str, description: str, icon: str = "▤", compact: bool = False) -> None:
    css_class = " empty-state-compact" if compact else ""
    st.markdown(f"<div class='empty-state{css_class}'><div class='empty-state-icon'>{icon}</div><div class='empty-state-title'>{title}</div><div class='empty-state-description'>{description}</div></div>", unsafe_allow_html=True)

def dataset_required() -> None:
    st.info("Chưa có dataset đang hoạt động. Hãy tải và chuẩn hóa dữ liệu trong Data Management để sử dụng chức năng này.", icon="ℹ️")

def metric_placeholder(label: str, description: str) -> None:
    st.markdown(f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>—</div><div class='metric-note'>{description}</div></div>", unsafe_allow_html=True)

def feature_card(icon: str, title: str, description: str, status: str = "Planned") -> None:
    st.markdown(f"<div class='feature-card'><div class='feature-icon'>{icon}</div><div class='feature-title'>{title}</div><div class='feature-description'>{description}</div><div class='feature-status'>{status}</div></div>", unsafe_allow_html=True)
