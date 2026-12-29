from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.services.forecasting_service import (
    DEFAULT_HORIZON,
    MODEL_LABELS,
    ForecastingError,
    build_monthly_revenue_input,
    run_forecast_experiment,
)
from src.ui.components import empty_state, page_header, render_page_feedback, section_heading
from src.ui.forecasting_components import (
    FORECAST_RESULT_KEY,
    FORECAST_RESULT_SIGNATURE_KEY,
    FORECAST_RESULT_SOURCE_KEY,
    dataframe_csv_bytes,
    render_forecast_source_selector,
)


_DEFAULT_MODELS = ["naive", "moving_average", "ses", "holt", "arima"]


def _number(value: Any, decimals: int = 2) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{float(value):,.{decimals}f}"


def _render_comparison(result: dict[str, Any]) -> None:
    comparison = result["comparison"].copy()
    if comparison.empty:
        empty_state(
            "No validation result",
            "The selected models could not produce comparable walk-forward validation folds.",
            "▥",
            compact=True,
        )
        return
    display = comparison.rename(columns={
        "Model": "Model",
        "Status": "Status",
        "MAE": "MAE",
        "RMSE": "RMSE",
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


def _render_forecast_chart(history: pd.Series, forecast: pd.DataFrame) -> None:
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=history.index.to_timestamp(),
        y=history.to_numpy(dtype=float),
        mode="lines+markers",
        name="Actual monthly Net Revenue",
        line={"width": 2},
    ))
    if (
        "LowerBound" in forecast.columns
        and "UpperBound" in forecast.columns
        and forecast["LowerBound"].notna().all()
        and forecast["UpperBound"].notna().all()
    ):
        figure.add_trace(go.Scatter(
            x=forecast["Period"],
            y=forecast["UpperBound"],
            mode="lines",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
            name="Prediction interval upper bound",
        ))
        figure.add_trace(go.Scatter(
            x=forecast["Period"],
            y=forecast["LowerBound"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(37, 99, 235, 0.14)",
            name="Prediction interval",
            hovertemplate="Lower bound: %{y:,.2f}<extra></extra>",
        ))
    figure.add_trace(go.Scatter(
        x=forecast["Period"],
        y=forecast["Forecast"],
        mode="lines+markers",
        name="Forecast",
        line={"dash": "dash", "width": 2},
    ))
    figure.update_layout(
        height=390,
        margin={"l": 10, "r": 10, "t": 20, "b": 10},
        xaxis_title="Month",
        yaxis_title="Net Revenue",
        legend_title_text="",
        hovermode="x unified",
    )
    st.plotly_chart(figure, use_container_width=True)


def _render_experiment(result: dict[str, Any], *, dataset_id: str, processing_id: str) -> None:
    best_model = result.get("best_model")
    comparison = result["comparison"]
    best_row = (
        comparison.loc[comparison["ModelKey"] == best_model].iloc[0]
        if best_model and not comparison.loc[comparison["ModelKey"] == best_model].empty
        else None
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Validation-selected model", MODEL_LABELS.get(best_model, "N/A"))
    c2.metric(
        f"{result.get('selection_metric') or 'Selection metric'}",
        _number(best_row[result["selection_metric"]] if best_row is not None and result.get("selection_metric") else None),
    )
    c3.metric("Validation folds", f"{result.get('validation_folds', 0):,}")
    c4.metric("Forecast horizon", f"{result['horizon']} months")

    if result.get("evaluation_status") == "INSUFFICIENT_HISTORY":
        st.warning(
            "Chưa đủ lịch sử để chọn mô hình bằng walk-forward validation. "
            "Không có mô hình nào được gắn nhãn Best Model."
        )
    elif result.get("evaluation_status") == "FINAL_FIT_FAILED":
        st.error(
            "Mô hình thắng ở validation không hoàn tất được final fit; không có mô hình thay thế "
            "đủ điều kiện để phát hành forecast."
        )
        if result.get("final_fit_error"):
            st.code(result["final_fit_error"])
    elif best_model:
        st.success(
            f"Mô hình được chọn theo {result.get('selection_metric')}: {MODEL_LABELS[best_model]}. "
            "Việc chọn dựa trên kết quả validation, không dựa trên độ phức tạp của mô hình."
        )

    if result.get("selected_fit_fallback"):
        st.warning(result["selected_fit_fallback"])
    if result.get("final_fit_error"):
        st.warning(result["final_fit_error"])

    section_heading("Model comparison", "All compared models use the same one-step-ahead validation target months.")
    _render_comparison(result)

    forecast_errors = result.get("forecast_errors") or {}
    if forecast_errors:
        with st.expander(f"Models without a final forecast ({len(forecast_errors)})"):
            for model_key, message in forecast_errors.items():
                st.warning(f"{MODEL_LABELS.get(model_key, model_key)}: {message}")

    forecasts = result.get("forecasts") or {}
    if not forecasts:
        empty_state(
            "No forecast available",
            "No selected model completed a valid final fit. Review model notes and provide more monthly history.",
            "⌁",
        )
        return

    default_display = best_model if best_model in forecasts else next(iter(forecasts))
    if st.session_state.get("forecast_display_model") not in forecasts:
        st.session_state["forecast_display_model"] = default_display
    display_model = st.selectbox(
        "Forecast model to display",
        list(forecasts),
        format_func=lambda key: MODEL_LABELS.get(key, key),
        key="forecast_display_model",
        help="This selector changes the displayed forecast only. It does not change the validation-selected model.",
    )
    if display_model != best_model:
        st.caption(
            "You are viewing a model forecast for inspection. It is not the validation-selected model."
        )
    forecast = forecasts[display_model]
    history = result["history"]
    interval_available = (
        forecast["LowerBound"].notna().all()
        and forecast["UpperBound"].notna().all()
    )
    if interval_available:
        st.caption(
            "The shaded band is a statsmodels prediction interval for this ARIMA-family forecast; "
            "it is not displayed as a confidence interval for model parameters."
        )
    else:
        st.caption(
            "This model does not provide a supported prediction interval in the current engine. "
            "No interval has been fabricated."
        )

    section_heading(
        "Historical revenue and forecast",
        f"Dataset {dataset_id} · Processing ID {processing_id}",
    )
    _render_forecast_chart(history, forecast)
    st.dataframe(forecast, use_container_width=True, hide_index=True)
    export = forecast.copy()
    export.insert(0, "ProcessingID", processing_id)
    export.insert(0, "DatasetID", dataset_id)
    export["ValidationSelectedModel"] = MODEL_LABELS.get(best_model, "") if best_model else ""
    export["ForecastModel"] = MODEL_LABELS.get(display_model, display_model)
    st.download_button(
        "Download forecast CSV",
        data=dataframe_csv_bytes(export),
        file_name=f"salesinsight_forecast_{processing_id[:12]}.csv",
        mime="text/csv",
        key="download_forecast_csv",
        type="primary",
    )


def render() -> None:
    page_header(
        "ANALYSIS / PREDICTIVE",
        "Revenue forecasting",
        "Forecast monthly Net Revenue from a selected successful ETL run and compare models using expanding-window validation.",
    )
    render_page_feedback("forecasting")
    selection = render_forecast_source_selector()
    if selection is None:
        return
    _, loaded, dataset_id, processing_id = selection

    try:
        forecast_input = build_monthly_revenue_input(loaded.frame)
    except ForecastingError as exc:
        st.warning(str(exc))
        st.info(
            "Forecasting requires at least two complete calendar months after excluding incomplete boundary months. "
            "Review the selected Processing ID or upload a longer date range."
        )
        return

    st.markdown("#### Forecast input profile")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Complete months", f"{len(forecast_input.series):,}")
    c2.metric("First model month", str(forecast_input.series.index.min()))
    c3.metric("Last model month", str(forecast_input.series.index.max()))
    c4.metric("Observed date coverage", f"{forecast_input.coverage_start} → {forecast_input.coverage_end}")
    if forecast_input.excluded_partial_months:
        st.warning(
            "Excluded incomplete boundary months: "
            + ", ".join(forecast_input.excluded_partial_months)
            + ". Their partial totals are not treated as full-month observations."
        )
    if forecast_input.zero_filled_months:
        st.info(
            "Months with no transactions inside the observed coverage were zero-filled: "
            + ", ".join(forecast_input.zero_filled_months)
            + ". This assumes no recorded transactions means zero revenue; it does not prove source completeness."
        )

    section_heading("Experiment configuration", "Default horizon is 3 months. Select seasonal models only when enough monthly history is available.")
    with st.form("forecast_experiment_form", clear_on_submit=False):
        c1, c2, c3 = st.columns([1, 1.3, 1])
        with c1:
            horizon = st.slider(
                "Forecast horizon (months)",
                min_value=1,
                max_value=36,
                value=DEFAULT_HORIZON,
                key="forecast_horizon",
            )
        with c2:
            model_keys = st.multiselect(
                "Models to evaluate",
                options=list(MODEL_LABELS),
                default=_DEFAULT_MODELS,
                format_func=lambda key: MODEL_LABELS[key],
                key="forecast_models",
            )
        with c3:
            moving_average_window = st.number_input(
                "Moving Average window",
                min_value=1,
                max_value=12,
                value=3,
                step=1,
                key="forecast_moving_average_window",
            )
        max_folds = st.slider(
            "Maximum walk-forward validation folds",
            min_value=3,
            max_value=12,
            value=6,
            key="forecast_max_folds",
        )
        run_clicked = st.form_submit_button("Run forecast experiment", type="primary", use_container_width=True)

    signature = (
        str(dataset_id),
        str(processing_id),
        int(horizon),
        tuple(model_keys),
        int(moving_average_window),
        int(max_folds),
    )
    if run_clicked:
        if not model_keys:
            st.error("Hãy chọn ít nhất một mô hình trước khi chạy forecasting.")
        else:
            try:
                with st.spinner("Fitting models and running walk-forward validation…"):
                    result = run_forecast_experiment(
                        forecast_input.series,
                        horizon=int(horizon),
                        models=model_keys,
                        max_folds=int(max_folds),
                        min_validation_folds=3,
                        moving_average_window=int(moving_average_window),
                    )
                st.session_state[FORECAST_RESULT_KEY] = result
                st.session_state[FORECAST_RESULT_SOURCE_KEY] = (str(dataset_id), str(processing_id))
                st.session_state[FORECAST_RESULT_SIGNATURE_KEY] = signature
                st.session_state.pop("forecast_display_model", None)
                st.success("Forecast experiment completed.")
            except ForecastingError as exc:
                st.error(f"Forecasting không thể hoàn tất: {exc}")
            except Exception as exc:
                st.error(f"Forecasting gặp lỗi không dự kiến: {type(exc).__name__}: {exc}")

    result = st.session_state.get(FORECAST_RESULT_KEY)
    result_signature = st.session_state.get(FORECAST_RESULT_SIGNATURE_KEY)
    if result is None:
        empty_state(
            "No forecast generated",
            "Configure the experiment above and run it to create a forecast from the selected Processing ID.",
            "↗",
        )
        return
    if tuple(result_signature or ()) != signature:
        st.info(
            "Cấu hình hoặc nguồn dữ liệu đã thay đổi kể từ lần chạy gần nhất. "
            "Chạy lại experiment để cập nhật forecast; kết quả cũ chưa được hiển thị như kết quả hiện tại."
        )
        return
    _render_experiment(result, dataset_id=dataset_id, processing_id=processing_id)
