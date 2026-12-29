# Phase 5 – Forecasting Engine Methodology

## Scope

This milestone implements reusable forecasting and walk-forward validation services. It does not yet connect the Streamlit Forecasting or Model Evaluation pages. Those pages must not display forecast values until the UI integration milestone calls the engine with a real successful ETL Processing ID.

## Source data contract

The engine accepts monthly revenue values or a Phase 4 Analytics frame. When an Analytics frame is used, it requires:
- InvoiceDate
- _NetRevenueForAnalytics

The adapter never reads Raw Data and never uses stored NetRevenue as the authoritative metric. Phase 4 remains responsible for classifying valid sales and confirmed returns and deriving Net Revenue. Forecasting operates on that already prepared frame and does not mutate it.

The adapter excludes an incomplete first or last calendar month by default when observed date coverage starts after the first day or ends before the final day of the month. A dataset with fewer than two complete months is rejected.

Months with no rows inside the covered date range are zero-filled. This is an explicit modeling assumption that no recorded transaction means zero revenue for that month. It is not proof that the original source file is complete. The engine records which months were zero-filled so the UI can disclose this assumption.

## Monthly series validation

- Dates are converted to monthly periods and duplicate rows in a month are summed.
- Missing periods can be zero-filled or rejected by the caller.
- Non-numeric, NaN, or infinite revenue values are rejected.
- Negative monthly Net Revenue is allowed because confirmed returns can exceed sales in a month.
- At least two monthly observations are required to form a time series.
- Forecast horizon must be an integer from 1 through 36 months.

## Models

| Key | Method | Minimum history for final fit | Definition |
|---|---|---:|---|
| naive | Naive | 2 months | Repeats the latest observed value |
| moving_average | Moving Average | 3 months | Mean of the last 3 months by default |
| ses | Simple Exponential Smoothing | 3 months | Level-only exponential smoothing |
| holt | Holt Linear Trend | 4 months | Additive level and linear trend |
| holt_winters | Holt-Winters | 24 months | Additive trend and additive 12-month seasonality |
| arima | ARIMA(1,1,1) | 8 months | Non-seasonal autoregressive integrated moving average |
| sarima | SARIMA(1,1,1) × (1,1,1,12) | 36 months | ARIMA with annual monthly seasonality |

These are documented baseline configurations, not automatic claims that each model is suitable for every dataset. Statsmodels fitting failures are surfaced per model with an explicit status and error message; failed models are not silently ranked.

## Walk-forward validation

Validation uses an expanding training window and one-step-ahead forecasts:
1. Fit only on months strictly before the target month.
2. Forecast the next month.
3. Compare that prediction with the observed target.
4. Extend the training window by one month and repeat.

A model is considered eligible for comparison only when there are at least three validation folds after its minimum training history. Eligible models use the same target months, ensuring a fair comparison. At most the latest six folds are used by default. Random train/test splitting is not used.

## Evaluation metrics

Let y_t be actual revenue and yhat_t be predicted revenue.

- MAE = mean of |y_t - yhat_t|.
- RMSE = square root of the mean squared error.
- MAPE = mean of |y_t - yhat_t| / |y_t| over non-zero actual months only, multiplied by 100.
- WAPE = sum of absolute errors divided by sum of absolute actual revenue, multiplied by 100.

MAPE omits zero actual months and reports the count used. WAPE is unavailable when the denominator is zero. Neither metric is replaced with a fabricated value.

## Model selection

Among models with complete, successful validation folds, choose the lowest WAPE. If WAPE is unavailable for every evaluated model, use the lowest MAE. Ties are resolved by MAE and then RMSE. Model complexity is not a selection criterion.

When history is too short to produce at least three folds, the service returns INSUFFICIENT_HISTORY and no best model. The UI must not label a model as best in this situation.

## Prediction intervals

ARIMA and SARIMA use statsmodels get_forecast().conf_int() and label bounds as prediction intervals. Naive, Moving Average, SES, Holt, and Holt-Winters do not publish bounds in this milestone; the service does not invent confidence intervals for them.

## Limitations and next milestone

- Fixed ARIMA/SARIMA orders are transparent baselines, not an automatic order-search procedure.
- No exogenous variables, promotion/calendar features, or business covariates are used.
- Monthly forecasts assume the past revenue series is informative about the future.
- Parameter tuning, diagnostics, residual analysis, UI controls, charting, and forecast CSV download are separate follow-up work.
- Forecasts should be reviewed alongside source coverage, zero-fill assumptions, and validation results before business use.