from __future__ import annotations
import pandas as pd
import streamlit as st
from src.ui.components import page_header, section_heading, empty_state, dataset_required

def render() -> None:
    page_header("ANALYSIS / MODEL EVALUATION","Model evaluation","Review out-of-sample forecasting accuracy and compare models using consistent time-aware validation windows.")
    if not st.session_state.get("active_dataset_id"): dataset_required()
    cols=st.columns(4,gap="medium")
    for col,label in zip(cols,["BEST MODEL","MAE","RMSE","WAPE"]):
        with col: st.markdown(f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>—</div><div class='metric-note'>Available after model evaluation</div></div>",unsafe_allow_html=True)
    section_heading("Model comparison","Metrics must be calculated on the same validation folds.")
    empty=pd.DataFrame(columns=["Model","MAE","RMSE","WAPE","MAPE","Validation folds"])
    st.dataframe(empty,use_container_width=True,hide_index=True)
    c1,c2=st.columns(2)
    with c1: empty_state("No evaluation results","Error charts will appear after rolling-origin backtesting.","▥",True)
    with c2: empty_state("No fold-level results","Fold variation will help assess model stability.","⌁",True)
    section_heading("Evaluation methodology")
    st.markdown("<div class='method-note'><strong>Time-aware validation</strong><p>SalesInsight will use rolling forecasting origin or expanding-window validation. Random train/test splitting is not used for time-series evaluation.</p><div class='method-tags'><span>MAE</span><span>RMSE</span><span>WAPE</span><span>MAPE when valid</span></div></div>",unsafe_allow_html=True)
