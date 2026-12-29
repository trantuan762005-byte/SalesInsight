from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.services.forecasting_service import (
    DEFAULT_HORIZON,
    MODEL_LABELS,
    ForecastingError,
    build_monthly_revenue_input,
    forecast_metrics,
    forecast_model,
    prepare_monthly_series,
    run_forecast_experiment,
    walk_forward_validate,
)


def monthly_history(periods: int = 48) -> pd.Series:
    index = pd.period_range("2021-01", periods=periods, freq="M")
    step = np.arange(periods, dtype=float)
    # Deterministic retail-like signal: trend + annual seasonality + small variation.
    values = 800.0 + step * 14.0 + 75.0 * np.sin(2.0 * np.pi * step / 12.0)
    values += 9.0 * np.cos(2.0 * np.pi * step / 6.0)
    return pd.Series(values, index=index, name="NetRevenue")


def test_prepare_monthly_series_aggregates_duplicates_and_zero_fills_missing_months():
    source = pd.DataFrame({
        "Period": ["2024-01-04", "2024-01-25", "2024-03-01"],
        "NetRevenue": [10.0, 20.0, 7.0],
    })
    series = prepare_monthly_series(source)
    assert series.index.tolist() == list(pd.period_range("2024-01", periods=3, freq="M"))
    assert series.tolist() == pytest.approx([30.0, 0.0, 7.0])


def test_missing_period_policy_can_reject_zero_filled_months():
    source = pd.DataFrame({
        "Period": ["2024-01-01", "2024-03-01"],
        "NetRevenue": [10.0, 7.0],
    })
    with pytest.raises(ForecastingError, match="Chuỗi thiếu 1 tháng"):
        prepare_monthly_series(source, missing_period_policy="error")


@pytest.mark.parametrize(
    "source, message",
    [
        (
            pd.DataFrame({"Period": ["bad-date"], "NetRevenue": [10.0]}),
            "kỳ tháng không hợp lệ",
        ),
        (
            pd.DataFrame({"Period": ["2024-01-01"], "NetRevenue": ["not-a-number"]}),
            "giá trị doanh thu không hợp lệ",
        ),
        (
            pd.DataFrame({"Period": ["2024-01-01"], "Revenue": [10.0]}),
            "Thiếu cột đầu vào",
        ),
    ],
)
def test_prepare_monthly_series_rejects_invalid_inputs(source, message):
    with pytest.raises(ForecastingError, match=message):
        prepare_monthly_series(source)


def test_prepare_monthly_series_rejects_single_period_and_invalid_policy():
    with pytest.raises(ForecastingError, match="tối thiểu 2 tháng"):
        prepare_monthly_series(pd.Series([10.0], index=pd.period_range("2024-01", periods=1, freq="M")))
    with pytest.raises(ForecastingError, match="missing_period_policy"):
        prepare_monthly_series(
            pd.Series([10.0, 12.0], index=pd.period_range("2024-01", periods=2, freq="M")),
            missing_period_policy="interpolate",
        )


def test_monthly_revenue_input_uses_authoritative_analytics_field_and_excludes_partial_boundaries():
    analytics = pd.DataFrame({
        "InvoiceDate": pd.to_datetime([
            "2024-01-15", "2024-02-29", "2024-03-01", "2024-04-30",
            "2024-05-01", "2024-05-20",
        ]),
        "_NetRevenueForAnalytics": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        # Deliberately inconsistent source column must not be read.
        "NetRevenue": [999.0] * 6,
    })
    original = analytics.copy(deep=True)
    prepared = build_monthly_revenue_input(analytics)
    assert prepared.series.index.tolist() == list(pd.period_range("2024-02", periods=3, freq="M"))
    assert prepared.series.tolist() == pytest.approx([20.0, 30.0, 40.0])
    assert prepared.excluded_partial_months == ("2024-01", "2024-05")
    assert prepared.zero_filled_months == ()
    pd.testing.assert_frame_equal(analytics, original)


def test_monthly_revenue_input_reports_months_without_transactions_as_zero():
    analytics = pd.DataFrame({
        "InvoiceDate": pd.to_datetime(["2024-01-01", "2024-03-31"]),
        "_NetRevenueForAnalytics": [25.0, 45.0],
    })
    prepared = build_monthly_revenue_input(analytics)
    assert prepared.series.tolist() == pytest.approx([25.0, 0.0, 45.0])
    assert prepared.zero_filled_months == ("2024-02",)


def test_monthly_revenue_input_fails_when_only_partial_months_remain():
    analytics = pd.DataFrame({
        "InvoiceDate": pd.to_datetime(["2024-01-15", "2024-01-20"]),
        "_NetRevenueForAnalytics": [25.0, 45.0],
    })
    with pytest.raises(ForecastingError, match="dưới 2 tháng hoàn chỉnh"):
        build_monthly_revenue_input(analytics)


def test_naive_and_moving_average_forecasts_are_deterministic():
    history = pd.Series([10.0, 20.0, 30.0, 40.0], index=pd.period_range("2024-01", periods=4, freq="M"))
    naive = forecast_model(history, "naive", horizon=3)
    moving = forecast_model(history, "moving_average", horizon=2, moving_average_window=3)
    assert naive["Forecast"].tolist() == pytest.approx([40.0, 40.0, 40.0])
    assert moving["Forecast"].tolist() == pytest.approx([30.0, 30.0])
    assert naive["Period"].tolist() == list(pd.period_range("2024-05", periods=3, freq="M").to_timestamp())


@pytest.mark.parametrize("model", ["ses", "holt", "holt_winters", "arima", "sarima"])
def test_statistical_models_return_finite_future_values(model):
    history = monthly_history()
    result = forecast_model(history, model, horizon=3)
    assert len(result) == 3
    assert result["Forecast"].notna().all()
    assert np.isfinite(result["Forecast"].to_numpy(dtype=float)).all()
    assert result["Period"].tolist() == list(pd.period_range(history.index[-1] + 1, periods=3, freq="M").to_timestamp())
    if model in {"arima", "sarima"}:
        assert result["LowerBound"].notna().all()
        assert result["UpperBound"].notna().all()
        assert set(result["IntervalType"]) == {"prediction_interval"}
    else:
        assert result["LowerBound"].isna().all()
        assert result["UpperBound"].isna().all()


def test_models_reject_insufficient_history_with_clear_reason():
    history = monthly_history(18)
    with pytest.raises(ForecastingError, match="Holt-Winters cần tối thiểu 24"):
        forecast_model(history, "holt_winters", horizon=3)
    with pytest.raises(ForecastingError, match="SARIMA.*cần tối thiểu 36"):
        forecast_model(history, "sarima", horizon=3)


def test_forecast_horizon_is_validated():
    history = monthly_history(12)
    with pytest.raises(ForecastingError, match="khoảng 1"):
        forecast_model(history, "naive", horizon=0)
    with pytest.raises(ForecastingError, match="số nguyên"):
        forecast_model(history, "naive", horizon=1.5)


def test_metrics_define_mape_and_wape_safely_with_zero_actuals():
    metrics = forecast_metrics([0.0, 100.0, 200.0], [10.0, 110.0, 180.0])
    assert metrics["mae"] == pytest.approx(40.0 / 3.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt((100.0 + 100.0 + 400.0) / 3.0))
    assert metrics["mape"] == pytest.approx(10.0)
    assert metrics["mape_observations"] == 2
    assert metrics["wape"] == pytest.approx(40.0 / 300.0 * 100.0)

    all_zero = forecast_metrics([0.0, 0.0], [2.0, -2.0])
    assert all_zero["mape"] is None
    assert all_zero["wape"] is None


def test_metrics_reject_mismatched_or_non_finite_vectors():
    with pytest.raises(ForecastingError, match="cùng số lượng"):
        forecast_metrics([1.0, 2.0], [1.0])
    with pytest.raises(ForecastingError, match="NaN/vô hạn"):
        forecast_metrics([1.0, np.nan], [1.0, 2.0])


def test_walk_forward_validation_uses_expanding_windows_and_common_target_months():
    history = monthly_history(24)
    result = walk_forward_validate(
        history,
        models=["naive", "moving_average", "ses"],
        max_folds=4,
        min_validation_folds=3,
    )
    assert result["evaluation_status"] == "AVAILABLE"
    assert result["best_model"] in {"naive", "moving_average", "ses"}
    assert result["validation_folds"] == 4
    predictions = result["validation_predictions"]
    assert set(predictions["ModelKey"]) == {"naive", "moving_average", "ses"}
    target_sets = predictions.groupby("ModelKey")["TargetPeriod"].apply(tuple)
    assert target_sets.nunique() == 1
    assert (predictions["OriginPeriod"] < predictions["TargetPeriod"]).all()


def test_short_history_does_not_claim_a_best_model():
    history = monthly_history(4)
    result = walk_forward_validate(
        history, models=["naive", "moving_average"], min_validation_folds=3
    )
    assert result["evaluation_status"] == "INSUFFICIENT_HISTORY"
    assert result["best_model"] is None
    assert set(result["comparison"]["Status"]) == {"INSUFFICIENT_HISTORY"}


def test_model_selection_uses_validation_scores_not_model_complexity():
    history = monthly_history(24)
    result = walk_forward_validate(
        history, models=["naive", "moving_average"], max_folds=6, min_validation_folds=3
    )
    comparison = result["comparison"].set_index("ModelKey")
    available = comparison.loc[comparison["WAPE"].notna()]
    expected = available.sort_values(["WAPE", "MAE", "RMSE"]).index[0]
    assert result["best_model"] == expected
    assert result["selection_metric"] == "WAPE"


def test_forecast_experiment_returns_all_model_outputs_and_validation_evidence():
    history = monthly_history(24)
    original = history.copy(deep=True)
    result = run_forecast_experiment(
        history,
        horizon=DEFAULT_HORIZON,
        models=["naive", "moving_average", "holt"],
        max_folds=3,
        min_validation_folds=3,
    )
    assert result["best_model"] in {"naive", "moving_average", "holt"}
    assert result["selected_forecast"] is not None
    assert len(result["selected_forecast"]) == DEFAULT_HORIZON
    assert set(result["forecasts"]) == {"naive", "moving_average", "holt"}
    pd.testing.assert_series_equal(history, original)


def test_period_index_with_nat_is_rejected_as_invalid_input():
    index = pd.PeriodIndex(["2024-01", "NaT", "2024-03"], freq="M")
    with pytest.raises(ForecastingError, match="kỳ tháng không hợp lệ"):
        prepare_monthly_series(pd.Series([10.0, 5.0, 12.0], index=index))


def test_nullable_revenue_series_returns_domain_error_not_pandas_conversion_error():
    index = pd.period_range("2024-01", periods=2, freq="M")
    source = pd.Series([10.0, pd.NA], index=index, dtype="Float64")
    with pytest.raises(ForecastingError, match="không hợp lệ hoặc không hữu hạn"):
        prepare_monthly_series(source)


def test_analytics_adapter_rejects_missing_revenue_on_valid_dated_rows():
    frame = pd.DataFrame({
        "InvoiceDate": pd.to_datetime(["2024-01-01", "2024-02-29"]),
        "_NetRevenueForAnalytics": pd.Series([10.0, pd.NA], dtype="Float64"),
    })
    with pytest.raises(ForecastingError, match="giá trị thiếu hoặc không hữu hạn"):
        build_monthly_revenue_input(frame)


def test_confidence_level_rejects_invalid_non_numeric_and_infinite_values():
    source = monthly_history(12)
    with pytest.raises(ForecastingError, match="confidence_level"):
        forecast_model(source, "arima", confidence_level="high")
    with pytest.raises(ForecastingError, match="confidence_level"):
        forecast_model(source, "arima", confidence_level=np.inf)


def test_numpy_integer_walk_forward_fold_counts_are_supported():
    source = monthly_history(18)
    result = walk_forward_validate(
        source,
        models=["naive"],
        max_folds=np.int64(3),
        min_validation_folds=np.int64(3),
    )
    assert result["evaluation_status"] == "AVAILABLE"
    assert result["validation_folds"] == 3
