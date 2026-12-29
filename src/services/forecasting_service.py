from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt, SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

MODEL_LABELS: dict[str, str] = {
    "naive": "Naive",
    "moving_average": "Moving Average",
    "ses": "Simple Exponential Smoothing",
    "holt": "Holt Linear Trend",
    "holt_winters": "Holt-Winters",
    "arima": "ARIMA(1,1,1)",
    "sarima": "SARIMA(1,1,1)×(0,0,1,12)",
}
MODEL_MIN_TRAIN: dict[str, int] = {
    "naive": 2,
    "moving_average": 3,
    "ses": 3,
    "holt": 4,
    "holt_winters": 24,
    "arima": 8,
    "sarima": 36,
}
DEFAULT_MODELS = tuple(MODEL_LABELS)
DEFAULT_HORIZON = 3
MAX_HORIZON = 36


class ForecastingError(ValueError):
    """Raised when the monthly revenue history cannot support a forecast."""


@dataclass(frozen=True)
class ForecastInput:
    """Monthly net revenue prepared from the authoritative Analytics frame."""

    series: pd.Series
    excluded_partial_months: tuple[str, ...]
    zero_filled_months: tuple[str, ...]
    coverage_start: str
    coverage_end: str


def _to_month_periods(values: Iterable[Any]) -> pd.PeriodIndex:
    raw = list(values)
    if not raw:
        raise ForecastingError("Không có ngày tháng để tạo chuỗi doanh thu.")
    try:
        if all(isinstance(value, pd.Period) for value in raw):
            return pd.PeriodIndex(raw, freq="M")
        parsed = pd.to_datetime(pd.Series(raw), errors="coerce")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ForecastingError(f"Không thể chuyển đổi kỳ doanh thu sang tháng: {exc}") from exc
    if parsed.isna().any():
        invalid_count = int(parsed.isna().sum())
        raise ForecastingError(f"Có {invalid_count} kỳ tháng không hợp lệ trong dữ liệu đầu vào.")
    return pd.PeriodIndex(parsed.dt.to_period("M"), freq="M")


def prepare_monthly_series(
    data: pd.DataFrame | pd.Series,
    *,
    date_column: str = "Period",
    value_column: str = "NetRevenue",
    missing_period_policy: str = "zero",
) -> pd.Series:
    """Validate and aggregate revenue to a continuous monthly PeriodIndex.

    Missing months are zero-filled only when the caller explicitly accepts the
    default zero policy. This is an assumption that the month had no recorded
    sales, not proof that the source extract is complete.
    """
    if missing_period_policy not in {"zero", "error"}:
        raise ForecastingError("missing_period_policy chỉ nhận 'zero' hoặc 'error'.")

    if isinstance(data, pd.Series):
        if isinstance(data.index, pd.PeriodIndex):
            periods = pd.PeriodIndex(data.index, freq="M")
        else:
            periods = _to_month_periods(data.index)
        values = pd.to_numeric(data, errors="coerce")
    elif isinstance(data, pd.DataFrame):
        missing = [column for column in (date_column, value_column) if column not in data.columns]
        if missing:
            raise ForecastingError("Thiếu cột đầu vào: " + ", ".join(missing))
        periods = _to_month_periods(data[date_column])
        values = pd.to_numeric(data[value_column], errors="coerce")
    else:
        raise ForecastingError("Đầu vào phải là pandas Series hoặc DataFrame.")

    numeric = values.to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        bad_count = int((~np.isfinite(numeric)).sum())
        raise ForecastingError(f"Có {bad_count} giá trị doanh thu không hợp lệ hoặc không hữu hạn.")
    if len(periods) != len(numeric):
        raise ForecastingError("Số kỳ tháng và số giá trị doanh thu không khớp.")

    frame = pd.DataFrame({"Period": periods, "Revenue": numeric})
    monthly = frame.groupby("Period", sort=True)["Revenue"].sum().astype(float)
    full_index = pd.period_range(monthly.index.min(), monthly.index.max(), freq="M")
    missing = full_index.difference(monthly.index)
    if len(missing) and missing_period_policy == "error":
        examples = ", ".join(str(period) for period in missing[:5])
        raise ForecastingError(
            f"Chuỗi thiếu {len(missing)} tháng (ví dụ: {examples}). "
            "Chọn chính sách zero-fill chỉ khi tháng vắng giao dịch được hiểu là doanh thu 0."
        )
    if len(missing):
        monthly = monthly.reindex(full_index, fill_value=0.0)
    else:
        monthly = monthly.reindex(full_index)
    monthly.index = pd.PeriodIndex(monthly.index, freq="M", name="Period")
    monthly.name = "NetRevenue"
    if len(monthly) < 2:
        raise ForecastingError("Cần tối thiểu 2 tháng doanh thu hợp lệ để tạo chuỗi thời gian.")
    if not np.isfinite(monthly.to_numpy(dtype=float)).all():
        raise ForecastingError("Chuỗi doanh thu theo tháng chứa giá trị NaN hoặc vô hạn.")
    return monthly.astype(float)


def build_monthly_revenue_input(
    analytics_frame: pd.DataFrame,
    *,
    exclude_partial_boundary_months: bool = True,
) -> ForecastInput:
    """Build a forecast input from Phase 4's authoritative derived net revenue.

    It intentionally requires _NetRevenueForAnalytics, which is created by
    prepare_analytics_frame. Source NetRevenue and Raw Data are never used.
    """
    required = {"InvoiceDate", "_NetRevenueForAnalytics"}
    missing = sorted(required.difference(analytics_frame.columns))
    if missing:
        raise ForecastingError(
            "Cần Analytics frame đã chuẩn hóa, thiếu: " + ", ".join(missing)
        )
    if analytics_frame.empty:
        raise ForecastingError("Analytics frame đang trống.")

    dates = pd.to_datetime(analytics_frame["InvoiceDate"], errors="coerce")
    revenue = pd.to_numeric(analytics_frame["_NetRevenueForAnalytics"], errors="coerce")
    valid = dates.notna() & revenue.notna() & np.isfinite(revenue.to_numpy(dtype=float))
    if not valid.any():
        raise ForecastingError("Không có ngày và Net Revenue hợp lệ để tổng hợp theo tháng.")

    source = pd.DataFrame({
        "Date": dates.loc[valid].reset_index(drop=True),
        "Revenue": revenue.loc[valid].astype(float).reset_index(drop=True),
    })
    coverage_start = source["Date"].min().date()
    coverage_end = source["Date"].max().date()
    source["Period"] = source["Date"].dt.to_period("M")
    observed = source.groupby("Period", sort=True)["Revenue"].sum()
    full_index = pd.period_range(observed.index.min(), observed.index.max(), freq="M")
    zero_filled = tuple(str(period) for period in full_index.difference(observed.index))

    partial_months: list[str] = []
    if exclude_partial_boundary_months:
        first = observed.index.min()
        last = observed.index.max()
        if coverage_start > first.start_time.date():
            partial_months.append(str(first))
        if coverage_end < last.end_time.date() and str(last) not in partial_months:
            partial_months.append(str(last))

    usable = observed.reindex(full_index, fill_value=0.0)
    if partial_months:
        usable = usable.loc[~usable.index.astype(str).isin(partial_months)]
    if len(usable) < 2:
        detail = ", ".join(partial_months) if partial_months else "không đủ dữ liệu"
        raise ForecastingError(
            "Sau khi loại các tháng biên chưa đủ ngày bao phủ, còn dưới 2 tháng hoàn chỉnh. "
            f"Tháng bị loại: {detail}. Hãy bổ sung lịch sử dữ liệu đầy đủ."
        )
    usable.index = pd.PeriodIndex(usable.index, freq="M", name="Period")
    usable.name = "NetRevenue"
    return ForecastInput(
        series=usable.astype(float),
        excluded_partial_months=tuple(partial_months),
        zero_filled_months=zero_filled,
        coverage_start=coverage_start.isoformat(),
        coverage_end=coverage_end.isoformat(),
    )


def _validate_model(model: str) -> str:
    key = str(model).strip().lower()
    if key not in MODEL_LABELS:
        raise ForecastingError(
            f"Model không được hỗ trợ: {model}. Chọn một trong: {', '.join(DEFAULT_MODELS)}."
        )
    return key


def _validate_horizon(horizon: int) -> int:
    if isinstance(horizon, bool) or int(horizon) != horizon:
        raise ForecastingError("Forecast horizon phải là số nguyên.")
    horizon = int(horizon)
    if not 1 <= horizon <= MAX_HORIZON:
        raise ForecastingError(f"Forecast horizon phải nằm trong khoảng 1–{MAX_HORIZON} tháng.")
    return horizon


def _forecast_values(
    series: pd.Series,
    model: str,
    horizon: int,
    *,
    moving_average_window: int = 3,
    confidence_level: float = 0.95,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Fit one model and return point forecasts plus optional prediction bounds."""
    if len(series) < MODEL_MIN_TRAIN[model]:
        raise ForecastingError(
            f"{MODEL_LABELS[model]} cần tối thiểu {MODEL_MIN_TRAIN[model]} tháng lịch sử; "
            f"hiện có {len(series)} tháng."
        )
    y = series.astype(float)
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None

    try:
        if model == "naive":
            predictions = np.repeat(float(y.iloc[-1]), horizon)
        elif model == "moving_average":
            window = int(moving_average_window)
            if window < 1:
                raise ForecastingError("Moving Average window phải lớn hơn 0.")
            if len(y) < window:
                raise ForecastingError(f"Moving Average window={window} cần ít nhất {window} tháng.")
            predictions = np.repeat(float(y.iloc[-window:].mean()), horizon)
        elif model == "ses":
            fitted = SimpleExpSmoothing(y, initialization_method="estimated").fit(optimized=True)
            predictions = np.asarray(fitted.forecast(horizon), dtype=float)
        elif model == "holt":
            fitted = Holt(y, initialization_method="estimated").fit(optimized=True)
            predictions = np.asarray(fitted.forecast(horizon), dtype=float)
        elif model == "holt_winters":
            fitted = ExponentialSmoothing(
                y,
                trend="add",
                seasonal="add",
                seasonal_periods=12,
                initialization_method="estimated",
            ).fit(optimized=True, use_brute=False)
            predictions = np.asarray(fitted.forecast(horizon), dtype=float)
        elif model == "arima":
            fitted = ARIMA(
                y,
                order=(1, 1, 1),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit()
            if not fitted.mle_retvals.get("converged", True):
                raise ForecastingError("ARIMA chưa hội tụ; không phát hành dự báo từ kết quả fit này.")
            forecast = fitted.get_forecast(steps=horizon)
            predictions = np.asarray(forecast.predicted_mean, dtype=float)
            bounds = np.asarray(forecast.conf_int(alpha=1.0 - confidence_level), dtype=float)
            lower, upper = bounds[:, 0], bounds[:, 1]
        else:
            fitted = SARIMAX(
                y,
                order=(1, 1, 1),
                seasonal_order=(0, 0, 1, 12),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=500)
            if not fitted.mle_retvals.get("converged", True):
                raise ForecastingError("SARIMA chưa hội tụ; không phát hành dự báo từ kết quả fit này.")
            forecast = fitted.get_forecast(steps=horizon)
            predictions = np.asarray(forecast.predicted_mean, dtype=float)
            bounds = np.asarray(forecast.conf_int(alpha=1.0 - confidence_level), dtype=float)
            lower, upper = bounds[:, 0], bounds[:, 1]
    except ForecastingError:
        raise
    except Exception as exc:
        raise ForecastingError(f"Fit {MODEL_LABELS[model]} thất bại: {type(exc).__name__}: {exc}") from exc

    if predictions.shape != (horizon,) or not np.isfinite(predictions).all():
        raise ForecastingError(f"{MODEL_LABELS[model]} trả về dự báo không hợp lệ.")
    if lower is not None and (
        upper is None or lower.shape != (horizon,) or upper.shape != (horizon,)
        or not np.isfinite(lower).all() or not np.isfinite(upper).all()
    ):
        raise ForecastingError(f"{MODEL_LABELS[model]} trả về khoảng dự báo không hợp lệ.")
    return predictions, lower, upper


def forecast_model(
    monthly_revenue: pd.Series | pd.DataFrame,
    model: str,
    *,
    horizon: int = DEFAULT_HORIZON,
    moving_average_window: int = 3,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    """Fit one model on all supplied history and forecast future calendar months."""
    key = _validate_model(model)
    steps = _validate_horizon(horizon)
    if not 0.5 < confidence_level < 1.0:
        raise ForecastingError("confidence_level phải nằm trong khoảng (0.5, 1.0).")
    series = prepare_monthly_series(monthly_revenue)
    values, lower, upper = _forecast_values(
        series,
        key,
        steps,
        moving_average_window=moving_average_window,
        confidence_level=confidence_level,
    )
    future_periods = pd.period_range(series.index[-1] + 1, periods=steps, freq="M")
    result = pd.DataFrame({
        "Period": future_periods.to_timestamp(),
        "Model": MODEL_LABELS[key],
        "Forecast": values,
        "LowerBound": lower if lower is not None else np.nan,
        "UpperBound": upper if upper is not None else np.nan,
        "IntervalType": "prediction_interval" if lower is not None else None,
    })
    return result


def forecast_metrics(actual: Iterable[float], predicted: Iterable[float]) -> dict[str, float | int | None]:
    """Compute error metrics with explicit handling for zero actual revenue."""
    actual_values = np.asarray(list(actual), dtype=float)
    predicted_values = np.asarray(list(predicted), dtype=float)
    if actual_values.size == 0 or actual_values.shape != predicted_values.shape:
        raise ForecastingError("Actual và Predicted phải có cùng số lượng phần tử và không được rỗng.")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ForecastingError("Actual hoặc Predicted chứa giá trị NaN/vô hạn.")
    errors = predicted_values - actual_values
    absolute_errors = np.abs(errors)
    nonzero = np.abs(actual_values) > 0
    actual_abs_total = float(np.abs(actual_values).sum())
    return {
        "mae": float(absolute_errors.mean()),
        "rmse": float(np.sqrt(np.square(errors).mean())),
        "mape": float((absolute_errors[nonzero] / np.abs(actual_values[nonzero])).mean() * 100.0)
        if nonzero.any() else None,
        "wape": float(absolute_errors.sum() / actual_abs_total * 100.0)
        if actual_abs_total > 0 else None,
        "mape_observations": int(nonzero.sum()),
        "wape_denominator": actual_abs_total,
    }


def walk_forward_validate(
    monthly_revenue: pd.Series | pd.DataFrame,
    *,
    models: Iterable[str] | None = None,
    max_folds: int = 6,
    min_validation_folds: int = 3,
    moving_average_window: int = 3,
) -> dict[str, Any]:
    """Expanding-window one-step validation using identical target months per model."""
    series = prepare_monthly_series(monthly_revenue)
    requested = tuple(dict.fromkeys(_validate_model(model) for model in (models or DEFAULT_MODELS)))
    if not requested:
        raise ForecastingError("Cần chọn ít nhất một model để đánh giá.")
    if min_validation_folds < 1 or max_folds < min_validation_folds:
        raise ForecastingError("max_folds phải lớn hơn hoặc bằng min_validation_folds và cả hai phải lớn hơn 0.")

    eligible = [
        model for model in requested
        if len(series) >= MODEL_MIN_TRAIN[model] + min_validation_folds
    ]
    rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    errors_by_model: dict[str, str] = {}
    best_model: str | None = None
    selection_metric = "WAPE"

    if eligible:
        common_min_train = max(MODEL_MIN_TRAIN[model] for model in eligible)
        origins = list(range(common_min_train, len(series)))[-max_folds:]
        for model in eligible:
            model_predictions: list[float] = []
            actuals: list[float] = []
            failed_message: str | None = None
            for origin in origins:
                train = series.iloc[:origin]
                target_period = series.index[origin]
                actual = float(series.iloc[origin])
                try:
                    predicted, _, _ = _forecast_values(
                        train,
                        model,
                        1,
                        moving_average_window=moving_average_window,
                    )
                except ForecastingError as exc:
                    failed_message = str(exc)
                    break
                point = float(predicted[0])
                model_predictions.append(point)
                actuals.append(actual)
                prediction_rows.append({
                    "ModelKey": model,
                    "Model": MODEL_LABELS[model],
                    "OriginPeriod": train.index[-1].to_timestamp(),
                    "TargetPeriod": target_period.to_timestamp(),
                    "Actual": actual,
                    "Predicted": point,
                    "AbsoluteError": abs(point - actual),
                })

            if failed_message:
                errors_by_model[model] = failed_message
                rows.append({
                    "ModelKey": model, "Model": MODEL_LABELS[model], "Status": "FAILED",
                    "MAE": None, "RMSE": None, "MAPE": None, "WAPE": None,
                    "ValidationFolds": len(model_predictions), "Error": failed_message,
                })
                continue

            metrics = forecast_metrics(actuals, model_predictions)
            rows.append({
                "ModelKey": model, "Model": MODEL_LABELS[model], "Status": "EVALUATED",
                "MAE": metrics["mae"], "RMSE": metrics["rmse"],
                "MAPE": metrics["mape"], "WAPE": metrics["wape"],
                "ValidationFolds": len(model_predictions), "Error": None,
            })
    else:
        common_min_train = None
        origins = []

    evaluated = [row for row in rows if row["Status"] == "EVALUATED"]
    if evaluated:
        comparable = [row for row in evaluated if row["WAPE"] is not None]
        if comparable:
            selection_metric = "WAPE"
            best_row = min(comparable, key=lambda row: (row["WAPE"], row["MAE"], row["RMSE"]))
        else:
            selection_metric = "MAE"
            best_row = min(evaluated, key=lambda row: (row["MAE"], row["RMSE"]))
        best_model = str(best_row["ModelKey"])

    evaluated_keys = {row["ModelKey"] for row in rows}
    for model in requested:
        if model not in evaluated_keys:
            rows.append({
                "ModelKey": model, "Model": MODEL_LABELS[model],
                "Status": "INSUFFICIENT_HISTORY", "MAE": None, "RMSE": None,
                "MAPE": None, "WAPE": None, "ValidationFolds": 0,
                "Error": (
                    f"Cần tối thiểu {MODEL_MIN_TRAIN[model] + min_validation_folds} tháng "
                    f"để có {min_validation_folds} validation folds; hiện có {len(series)}."
                ),
            })
    comparison = pd.DataFrame(rows)
    if not comparison.empty:
        comparison["_status_order"] = comparison["Status"].map(
            {"EVALUATED": 0, "FAILED": 1, "INSUFFICIENT_HISTORY": 2}
        )
        comparison = comparison.sort_values(
            ["_status_order", "WAPE", "MAE"], na_position="last"
        ).drop(columns="_status_order").reset_index(drop=True)
    validation_predictions = pd.DataFrame(prediction_rows, columns=[
        "ModelKey", "Model", "OriginPeriod", "TargetPeriod", "Actual", "Predicted", "AbsoluteError",
    ])
    return {
        "comparison": comparison,
        "validation_predictions": validation_predictions,
        "best_model": best_model,
        "selection_metric": selection_metric if best_model else None,
        "evaluation_status": "AVAILABLE" if best_model else "INSUFFICIENT_HISTORY",
        "validation_folds": len(origins),
        "common_min_train": common_min_train,
        "validation_policy": "Expanding window; one-step-ahead; identical target months across eligible models.",
        "errors": errors_by_model,
    }


def run_forecast_experiment(
    monthly_revenue: pd.Series | pd.DataFrame,
    *,
    horizon: int = DEFAULT_HORIZON,
    models: Iterable[str] | None = None,
    max_folds: int = 6,
    min_validation_folds: int = 3,
    moving_average_window: int = 3,
) -> dict[str, Any]:
    """Validate models, fit available models on all history, and return forecasts."""
    series = prepare_monthly_series(monthly_revenue)
    steps = _validate_horizon(horizon)
    requested = tuple(dict.fromkeys(_validate_model(model) for model in (models or DEFAULT_MODELS)))
    evaluation = walk_forward_validate(
        series,
        models=requested,
        max_folds=max_folds,
        min_validation_folds=min_validation_folds,
        moving_average_window=moving_average_window,
    )
    forecasts: dict[str, pd.DataFrame] = {}
    forecast_errors: dict[str, str] = {}
    for model in requested:
        try:
            forecasts[model] = forecast_model(
                series,
                model,
                horizon=steps,
                moving_average_window=moving_average_window,
            )
        except ForecastingError as exc:
            forecast_errors[model] = str(exc)
    selected = evaluation["best_model"]
    return {
        "history": series.copy(deep=True),
        "horizon": steps,
        "comparison": evaluation["comparison"],
        "validation_predictions": evaluation["validation_predictions"],
        "best_model": selected,
        "selection_metric": evaluation["selection_metric"],
        "evaluation_status": evaluation["evaluation_status"],
        "validation_folds": evaluation["validation_folds"],
        "validation_policy": evaluation["validation_policy"],
        "forecasts": forecasts,
        "forecast_errors": forecast_errors,
        "selected_forecast": forecasts.get(selected) if selected else None,
    }
