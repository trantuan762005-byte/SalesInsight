from __future__ import annotations

import streamlit as st

from config import APP_VERSION
from src.ui.nav_config import NAV_ITEMS
from src.ui.state import get_active_dataset


def _select_page(page_id: str) -> None:
    st.session_state.active_page = page_id


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-lockup">
              <div class="brand-mark"><span>⌁</span></div>
              <div>
                <div class="brand-name">Sales<span>Insight</span></div>
                <div class="brand-subtitle">RETAIL ANALYTICS PLATFORM</div>
              </div>
            </div>
            <div class="sidebar-rule"></div>
            """,
            unsafe_allow_html=True,
        )
        active_page = st.session_state.get("active_page", "overview")
        for group in ("WORKSPACE", "ANALYSIS", "INSIGHTS & OUTPUT"):
            st.markdown(f"<div class='nav-group-label'>{group}</div>", unsafe_allow_html=True)
            for item in (entry for entry in NAV_ITEMS if entry["group"] == group):
                st.button(
                    f"{item['icon']}   {item['label']}",
                    key=f"nav_{item['id']}",
                    type="primary" if active_page == item["id"] else "secondary",
                    use_container_width=True,
                    on_click=_select_page,
                    args=(item["id"],),
                )
        st.markdown(
            "<div class='sidebar-rule sidebar-rule-bottom'></div><div class='nav-group-label'>ACTIVE DATASET</div>",
            unsafe_allow_html=True,
        )
        datasets = [
            item for item in st.session_state.get("datasets", [])
            if isinstance(item, dict) and item.get("id") is not None
        ]
        if datasets:
            dataset_names = {str(item["id"]): item.get("name", f"Dataset {item['id']}") for item in datasets}
            options = list(dataset_names)
            current = st.session_state.get("active_dataset_id")
            current = str(current) if current is not None else None
            selected = st.selectbox(
                "Select dataset",
                options=options,
                index=options.index(current) if current in options else None,
                placeholder="Choose a dataset",
                format_func=lambda value: dataset_names[value],
                key="_sidebar_dataset_selector",
                label_visibility="collapsed",
            )
            st.session_state.active_dataset_id = selected
            active_dataset = get_active_dataset(st.session_state)
            if active_dataset and active_dataset.get("row_count") is not None:
                st.caption(f"{active_dataset['row_count']:,} rows · Session workspace")
            else:
                st.caption("Session workspace")
        else:
            st.markdown(
                """
                <div class="dataset-empty">
                  <div class="dataset-empty-icon">▤</div>
                  <div class="dataset-empty-title">No dataset connected</div>
                  <div class="dataset-empty-copy">Import a sales file to activate data-driven analysis.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "＋  Add a dataset",
                key="sidebar_go_data_management",
                use_container_width=True,
                on_click=_select_page,
                args=("data_management",),
            )
        st.markdown(
            f"<div class='sidebar-bottom'><span class='status-dot'></span> Local workspace <span class='version-tag'>v{APP_VERSION}</span></div>",
            unsafe_allow_html=True,
        )
    return st.session_state.get("active_page", "overview")
