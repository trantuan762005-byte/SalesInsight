from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.services.forecasting_service import MODEL_LABELS
from src.ui.components import empty_state, page_header, render_page_feedback, section_heading
from src.ui.forecasting_components import (
    FORECAST_RESULT_KEY,
    FORECAST_RESULT_SOURCE_KEY,
    dataframe_csv_bytes,
    render_forecast_source_selector,
)


def _display_metric(value) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):,.2f}"


def _go_to_forecasting() -> None:
    st.session_state.active_page = "forecasting"


def render() -> None:
    page_header(
        "ANALYSIS / MODEL EVALUATION",
        "Model evaluation",
        "Review out-of-sample accuracy from the latest forecasting experiment for the selected successful ETL Processing ID.",
    )
    render_page_feedback("model_evaluation")
    selection = render_forecast_source_selector()
    if selection is None:
        return
    _, loaded, dataset_id, processing_id = selection

    result = st.session_state.get(FORECAST_RESULT_KEY)
    result_source = st.session_state.get(FORECAST_RESULT_SOURCE_KEY)
    if result is None or tuple(result_source or ()) != (str(dataset_id), str(processing_id)):
        empty_state(
            "No matching evaluation result",
            "Run a forecast experiment for this exact Dataset and Processing ID. Results from a different ETL run are not reused.",
            "▥",
        )
        st.button(
            "Open Forecasting",
            key="evaluation_open_forecasting",
            type="primary",
            on_click=_go_to_forecasting,
        )
        return

    st.caption(
        f"Dataset: {loaded.dataset.get('name', dataset_id)} · "
        f"Processing ID: {processing_id} · "
        f"Validation policy: {result.get('validation_policy', 'N/A')}"
    )
    st.markdown("#### Evaluation summary")
    comparison = result.get("comparison", pd.DataFrame())
    best_model = result.get("best_model")
    best_row = (
        comparison.loc[comparison["ModelKey"] == best_model].iloc[0]
        if best_model and not comparison.empty and (comparison["ModelKey"] == best_model).any()
        else None
    )
    if result.get("evaluation_status") == "AVAILABLE" and best_row is not None:
        st.success(
            f"Validation-selected model: {MODEL_LABELS.get(best_model, best_model)} "
            f"using {result.get('selection_metric') or 'validation score'}."
        )
    elif result.get("evaluation_status") == "FINAL_FIT_FAILED":
        st.error("Không thể phát hành forecast từ mô hình đã chọn sau khi final fit.")
    else:
        st.warning(
            "Insufficient history: chưa có đủ validation folds để xác định mô hình tốt nhất. "
            "Không có Best Model được công bố."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best model", MODEL_LABELS.get(best_model, "N/A") if best_row is not None else "N/A")
    c2.metric("MAE", _display_metric(best_row["MAE"] if best_row is not None else None))
    c3.metric("RMSE", _display_metric(best_row["RMSE"] if best_row is not None else None))
    c4.metric("WAPE", _display_metric(best_row["WAPE"] if best_row is not None else None))

    section_heading(
        "Model comparison",
        "Scores are calculated from expanding-window, one-step-ahead predictions. All evaluated models use the same target months.",
    )
    if comparison.empty:
        st.info("Không có model comparison để hiển thị.")
    else:
        display = comparison.rename(columns={
            "MAPE": "MAPE (%)",
            "WAPE": "WAPE (%)",
            "ValidationFolds": "Validation folds",
            "Error": "Model note",
        })
        columns = [
            column for column in (
                "Model", "Status", "MAE", "RMSE", "MAPE (%)", "WAPE (%)",
                "Validation folds", "Model note",
            ) if column in display.columns
        ]
        st.dataframe(display[columns], use_container_width=True, hide_index=True)

    predictions = result.get("validation_predictions", pd.DataFrame())
    section_heading("Walk-forward validation", "Each prediction is generated using only months strictly before its target month.")
    if predictions.empty:
        empty_state(
            "No validation folds available",
            "The selected model set and available history did not produce a complete validation comparison.",
            "⌁",
            compact=True,
        )
    else:
        available_models = predictions["ModelKey"].dropna().astype(str).unique().tolist()
        default_model = best_model if best_model in available_models else available_models[0]
        if st.session_state.get("evaluation_display_model") not in available_models:
            st.session_state["evaluation_display_model"] = default_model
        selected_model = st.selectbox(
            "Validation model",
            available_models,
            format_func=lambda key: MODEL_LABELS.get(key, key),
            key="evaluation_display_model",
        )
        model_predictions = predictions.loc[predictions["ModelKey"] == selected_model].copy()
        long = model_predictions.melt(
            id_vars=["TargetPeriod"],
            value_vars=["Actual", "Predicted"],
            var_name="Series",
            value_name="Net Revenue",
        )
        figure = px.line(
            long,
            x="TargetPeriod",
            y="Net Revenue",
            color="Series",
            markers=True,
            title=f"Actual vs Predicted · {MODEL_LABELS.get(selected_model, selected_model)}",
        )
        figure.update_layout(
            height=360,
            margin={"l": 10, "r": 10, "t": 40, "b": 10},
            legend_title_text="",
            hovermode="x unified",
        )
        st.plotly_chart(figure, use_container_width=True)

        residual_chart = px.bar(
            model_predictions,
            x="TargetPeriod",
            y="AbsoluteError",
            title="Absolute validation error by target month",
        )
        residual_chart.update_layout(height=280, margin={"l": 10, "r": 10, "t": 40, "b": 10})
        st.plotly_chart(residual_chart, use_container_width=True)

        st.dataframe(
            model_predictions[[
                "OriginPeriod", "TargetPeriod", "Actual", "Predicted", "AbsoluteError",
            ]],
            use_container_width=True,
            hide_index=True,
        )
        st.download_button(
            "Download walk-forward validation CSV",
            data=dataframe_csv_bytes(predictions),
            file_name=f"salesinsight_validation_{processing_id[:12]}.csv",
            mime="text/csv",
            key="download_validation_csv",
        )

    section_heading("Evaluation methodology")
    st.markdown(
        """
        <div class="method-note">
          <strong>Expanding-window, one-step-ahead validation</strong>
          <p>At every fold, the model is fitted only on historical months before the target month. The training window expands by one month for the next fold. Random train/test splitting is not used.</p>
          <div class="method-tags"><span>MAE</span><span>RMSE</span><span>WAPE</span><span>MAPE excludes zero actuals</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "MAPE is unavailable when every actual value in the evaluation folds is zero. "
        "WAPE is unavailable when the sum of absolute actual values is zero. "
        "No unavailable metric is replaced with a fabricated zero."
    )
