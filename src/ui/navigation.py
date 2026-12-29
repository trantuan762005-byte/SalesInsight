from __future__ import annotations
import streamlit as st

NAV_ITEMS = [
    {"id":"overview","label":"Overview","icon":"▦","group":"WORKSPACE"},
    {"id":"data_management","label":"Data Management","icon":"▤","group":"WORKSPACE"},
    {"id":"sales_analytics","label":"Sales Analytics","icon":"▥","group":"ANALYSIS"},
    {"id":"forecasting","label":"Revenue Forecasting","icon":"↗","group":"ANALYSIS"},
    {"id":"model_evaluation","label":"Model Evaluation","icon":"◫","group":"ANALYSIS"},
    {"id":"business_insights","label":"Business Insights","icon":"✧","group":"INSIGHTS & OUTPUT"},
    {"id":"reports","label":"Reports & Export","icon":"▧","group":"INSIGHTS & OUTPUT"},
]

def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("<div class='brand-lockup'><div class='brand-mark'>↗</div><div><div class='brand-name'>Sales<span>Insight</span></div><div class='brand-subtitle'>RETAIL INTELLIGENCE</div></div></div>", unsafe_allow_html=True)
        st.markdown("<div class='sidebar-rule'></div>", unsafe_allow_html=True)
        selected_id = st.session_state.get("active_page", "overview")
        for group in ("WORKSPACE", "ANALYSIS", "INSIGHTS & OUTPUT"):
            st.markdown(f"<div class='nav-group-label'>{group}</div>", unsafe_allow_html=True)
            for item in [x for x in NAV_ITEMS if x["group"] == group]:
                if st.button(f"{item['icon']}   {item['label']}", key=f"nav_{item['id']}", use_container_width=True, type="primary" if selected_id == item["id"] else "secondary"):
                    st.session_state.active_page = item["id"]
                    st.rerun()
        st.markdown("<div class='sidebar-rule'></div><div class='nav-group-label'>ACTIVE DATASET</div>", unsafe_allow_html=True)
        datasets = st.session_state.get("datasets", [])
        active_id = st.session_state.get("active_dataset_id")
        if datasets:
            names = {item["id"]: item["name"] for item in datasets}
            ids = list(names)
            index = ids.index(active_id) if active_id in ids else 0
            st.session_state.active_dataset_id = st.selectbox("Select dataset", ids, index=index, format_func=lambda key: names[key], label_visibility="collapsed", key="sidebar_dataset_selector")
            st.caption("Dataset switching is currently session-based.")
        else:
            st.markdown("<div class='dataset-empty'><div class='dataset-empty-icon'>▤</div><div class='dataset-empty-title'>No dataset connected</div><div class='dataset-empty-copy'>Upload a sales file to activate analytics and forecasting.</div></div>", unsafe_allow_html=True)
        st.markdown("<div class='sidebar-bottom'><span class='status-dot'></span> Local workspace <span class='version-tag'>v0.1</span></div>", unsafe_allow_html=True)
    return st.session_state.get("active_page", "overview")
