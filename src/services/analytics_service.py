from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from io import StringIO
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_ANALYTICS_COLUMNS = ("InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice")
OPTIONAL_DIMENSIONS = ("Product", "StockCode", "Category", "CustomerID", "Country", "Region")
SUCCESS_STATUS = "SUCCEEDED"
RETURN_CALCULATED_STATUS = "CALCULATED_FROM_EXPLICIT_MARKER"
_UNKNOWN_VALUES = {"", "unknown", "nan", "none", "null", "<na>"}


class AnalyticsDataError(ValueError):
    """Raised when a selected ETL output cannot be used for analytics."""


@dataclass(frozen=True)
class AnalyticsDataset:
    dataset: dict[str, Any]
    processing_run: dict[str, Any]
    frame: pd.DataFrame
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnalyticsFilters:
    start_date: date | datetime | None = None
    end_date: date | datetime | None = None
    product: str | None = None
    category: str | None = None
    country: str | None = None
    customer: str | None = None
    transaction_type: str | None = None


class AnalyticsService:
    """Read-only facade over Phase 3 Processed Data; no Raw Data fallback."""

    def __init__(self, storage: Any):
        if storage is None:
            raise AnalyticsDataError("Storage chưa sẵn sàng. Hãy kiểm tra cấu hình lưu trữ.")
        self.storage = storage

    def list_datasets(self) -> list[dict[str, Any]]:
        return [
            item for item in self.storage.list_datasets()
            if isinstance(item, dict) and item.get("id") is not None
        ]

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        dataset = next(
            (item for item in self.list_datasets() if str(item.get("id")) == str(dataset_id)),
            None,
        )
        if dataset is None:
            raise AnalyticsDataError(f"Không tìm thấy dataset '{dataset_id}'.")
        return dataset

    def list_successful_runs(self, dataset_id: str) -> list[dict[str, Any]]:
        self.get_dataset(dataset_id)
        return sorted(
            [
                run for run in self.storage.list_etl_runs(dataset_id)
                if isinstance(run, dict)
                and run.get("status") == SUCCESS_STATUS
                and run.get("processing_id")
                and str(run.get("dataset_id", dataset_id)) == str(dataset_id)
            ],
            key=lambda run: str(run.get("completed_at") or run.get("started_at") or ""),
            reverse=True,
        )

    def load_processed_data(self, dataset_id: str, processing_id: str) -> AnalyticsDataset:
        if not processing_id:
            raise AnalyticsDataError("Hãy chọn một Processing ID thành công.")
        dataset = self.get_dataset(dataset_id)
        run = next(
            (r for r in self.list_successful_runs(dataset_id)
             if str(r.get("processing_id")) == str(processing_id)),
            None,
        )
        if run is None:
            raise AnalyticsDataError(
                "Processing ID không thuộc dataset này hoặc ETL chưa SUCCEEDED. "
                "Hãy chọn ETL run thành công trong Data Management."
            )
        # This is the only data-loading path used by Analytics.
        stored = self.storage.read_processed_frame(dataset_id, processing_id)
        if not isinstance(stored, pd.DataFrame):
            raise AnalyticsDataError("Storage không trả về Processed Data dạng DataFrame.")
        if stored.empty:
            raise AnalyticsDataError("Processed Data đang trống; chưa thể phân tích.")
        frame, warnings = prepare_analytics_frame(stored)
        return AnalyticsDataset(dataset, run, frame, tuple(warnings))


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _boolean(series: pd.Series) -> pd.Series:
    truthy = {"true", "1", "yes", "y", "t"}
    return series.map(
        lambda value: (
            bool(value) if isinstance(value, (bool, np.bool_))
            else value != 0 if isinstance(value, (int, float, np.number)) and not pd.isna(value)
            else value.strip().lower() in truthy if isinstance(value, str)
            else False
        )
    ).fillna(False).astype(bool)


def _valid_dimension(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return text.notna() & ~text.str.lower().isin(_UNKNOWN_VALUES)


def _date_only(value: date | datetime) -> date:
    return value.date() if isinstance(value, datetime) else value


def date_bounds(frame: pd.DataFrame) -> tuple[date | None, date | None]:
    values = frame["InvoiceDate"].dropna()
    if values.empty:
        return None, None
    return values.min().date(), values.max().date()


def prepare_analytics_frame(processed: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Derive authoritative financial measures on a deep in-memory copy.

    Sign convention: GrossRevenue and ReturnValue are non-negative amounts;
    ReturnValue is a deduction. NetRevenue = GrossRevenue - ReturnValue.
    Negative LineAmount on a confirmed return is not summed as revenue;
    ReturnValue is only recognized when Phase 3 explicitly marked it calculated.
    """
    if not isinstance(processed, pd.DataFrame) or processed.empty:
        raise AnalyticsDataError("Processed Data không phải DataFrame hợp lệ hoặc không có bản ghi.")
    missing = [column for column in REQUIRED_ANALYTICS_COLUMNS if column not in processed.columns]
    if missing:
        raise AnalyticsDataError(
            "Processed Data thiếu trường bắt buộc: " + ", ".join(missing)
            + ". Hãy kiểm tra Column Mapping và chạy lại ETL."
        )

    frame = processed.copy(deep=True)
    warnings: list[str] = []
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce")
    invalid_dates = int(frame["InvoiceDate"].isna().sum())
    if invalid_dates:
        warnings.append(f"Bỏ qua {invalid_dates:,} dòng có InvoiceDate không hợp lệ khi tổng hợp thời gian.")

    frame["Quantity"] = _numeric(frame["Quantity"])
    frame["UnitPrice"] = _numeric(frame["UnitPrice"])
    invalid_numeric = int((frame["Quantity"].isna() | frame["UnitPrice"].isna()).sum())
    if invalid_numeric:
        warnings.append(f"Bỏ qua {invalid_numeric:,} dòng có Quantity/UnitPrice không hợp lệ.")

    if "IsCancelled" in frame:
        cancelled = _boolean(frame["IsCancelled"])
    else:
        invoice = frame["InvoiceNo"].astype("string").str.strip().str.upper()
        cancelled = invoice.str.startswith("C", na=False)
        warnings.append("Thiếu IsCancelled; tạm nhận diện hóa đơn hủy theo tiền tố C.")
    frame["IsCancelled"] = cancelled

    if "LineType" in frame:
        line_type = frame["LineType"].astype("string").str.strip().str.upper()
        line_type = line_type.fillna("UNKNOWN_ADJUSTMENT")
    else:
        line_type = pd.Series("UNKNOWN_ADJUSTMENT", index=frame.index, dtype="string")
        line_type.loc[frame["Quantity"].gt(0)] = "NORMAL_SALE"
        warnings.append(
            "Thiếu LineType; chỉ Quantity dương được coi là NORMAL_SALE. "
            "Quantity âm vẫn là UNKNOWN_ADJUSTMENT, không phải Return đã xác nhận."
        )
    line_type.loc[cancelled] = "CANCELLED_TRANSACTION"
    frame["LineType"] = line_type

    if "LineAmount" in frame:
        amount = _numeric(frame["LineAmount"])
    else:
        amount = frame["Quantity"] * frame["UnitPrice"]
        warnings.append("Thiếu LineAmount; tạm tính Quantity × UnitPrice trong bộ nhớ.")
    frame["LineAmount"] = amount

    # A sale must be explicitly NORMAL_SALE, not cancelled, dated and numeric.
    valid_sale = (
        line_type.eq("NORMAL_SALE")
        & ~cancelled
        & frame["InvoiceDate"].notna()
        & frame["Quantity"].gt(0)
        & frame["UnitPrice"].ge(0)
        & amount.notna()
        & amount.ge(0)
    )
    invalid_sale_amount = int(
        (line_type.eq("NORMAL_SALE") & ~cancelled & (amount.isna() | amount.lt(0))).sum()
    )
    if invalid_sale_amount:
        warnings.append(
            f"{invalid_sale_amount:,} dòng NORMAL_SALE có LineAmount thiếu/âm đã bị loại khỏi Gross Revenue."
        )

    # Preserve source values for audit; never trust them as authoritative.
    derived_gross = amount.where(valid_sale, 0.0).fillna(0.0)
    if "GrossRevenue" in frame:
        stored_gross = _numeric(frame["GrossRevenue"])
        frame["StoredGrossRevenue"] = stored_gross
        gross_difference = stored_gross - derived_gross
        gross_inconsistent = stored_gross.notna() & ~np.isclose(
            stored_gross.fillna(0.0).to_numpy(dtype=float),
            derived_gross.to_numpy(dtype=float),
            rtol=1e-9, atol=0.01,
        )
        frame["GrossRevenueDifference"] = gross_difference
        frame["GrossRevenueInconsistent"] = gross_inconsistent
        if gross_inconsistent.any():
            warnings.append(
                f"Stored GrossRevenue lệch quy tắc doanh thu hợp lệ ở {int(gross_inconsistent.sum()):,} dòng; đã dùng tính lại."
            )
    else:
        frame["StoredGrossRevenue"] = np.nan
        frame["GrossRevenueDifference"] = np.nan
        frame["GrossRevenueInconsistent"] = False
    frame["GrossRevenue"] = derived_gross

    # ReturnValue is authoritative only when ETL says the return value was
    # explicitly calculated from a trusted return marker.
    if "ReturnValue" in frame:
        stored_return = _numeric(frame["ReturnValue"])
        frame["StoredReturnValue"] = stored_return
    else:
        stored_return = pd.Series(np.nan, index=frame.index, dtype=float)
        frame["StoredReturnValue"] = stored_return
        warnings.append("Thiếu ReturnValue; không tự suy ra giá trị trả hàng từ Quantity âm.")

    if "ReturnValueStatus" in frame:
        return_status = frame["ReturnValueStatus"].astype("string").str.strip().str.upper()
        explicit_calculation = return_status.eq(RETURN_CALCULATED_STATUS)
        disabled_returns = (
            frame["LineType"].eq("RETURN_TRANSACTION")
            & return_status.eq("NOT_CALCULATED_POLICY_DISABLED")
        )
        if disabled_returns.any():
            warnings.append(
                f"ETL không bật chính sách tính Return Value cho {int(disabled_returns.sum()):,} dòng hàng trả; "
                "Return Value chưa xác định không có nghĩa là không phát sinh hàng trả."
            )
    else:
        explicit_calculation = pd.Series(False, index=frame.index)
        if frame["LineType"].eq("RETURN_TRANSACTION").any():
            warnings.append("Thiếu ReturnValueStatus; không đủ bằng chứng để ghi nhận Return Value.")
    confirmed_return = (
        frame["LineType"].eq("RETURN_TRANSACTION")
        & ~cancelled
        & explicit_calculation
        & stored_return.notna()
        & frame["InvoiceDate"].notna()
    )
    invalid_return_sign = confirmed_return & stored_return.lt(0)
    if invalid_return_sign.any():
        warnings.append(
            f"{int(invalid_return_sign.sum()):,} ReturnValue âm đã được chuẩn hóa về giá trị dương theo quy ước khấu trừ."
        )
    derived_return = stored_return.abs().where(confirmed_return, 0.0).fillna(0.0)
    if "ReturnValue" in frame:
        return_difference = stored_return.abs() - derived_return
        return_inconsistent = stored_return.notna() & ~np.isclose(
            stored_return.abs().fillna(0.0).to_numpy(dtype=float),
            derived_return.to_numpy(dtype=float),
            rtol=1e-9, atol=0.01,
        )
        frame["ReturnValueDifference"] = return_difference
        frame["ReturnValueInconsistent"] = return_inconsistent
        if return_inconsistent.any():
            warnings.append(
                f"Stored ReturnValue không khớp với các dòng trả hàng đã xác nhận ở "
                f"{int(return_inconsistent.sum()):,} dòng; đã dùng giá trị được tính theo trạng thái ETL."
            )
    else:
        frame["ReturnValueDifference"] = np.nan
        frame["ReturnValueInconsistent"] = False
    frame["ReturnValue"] = derived_return

    # Expose financial audit evidence to the UI and exports.
    if "NetRevenue" in frame:
        stored_net = _numeric(frame["NetRevenue"])
    else:
        stored_net = pd.Series(np.nan, index=frame.index, dtype=float)
        warnings.append("Thiếu NetRevenue nguồn; đã dựng theo Gross Revenue trừ Return Value.")
    frame["StoredNetRevenue"] = stored_net
    derived_net = frame["GrossRevenue"] - frame["ReturnValue"]
    difference = stored_net - derived_net
    inconsistent = stored_net.notna() & ~np.isclose(
        stored_net.fillna(0.0).to_numpy(dtype=float),
        derived_net.to_numpy(dtype=float),
        rtol=1e-9, atol=0.01,
    )
    frame["NetRevenueDifference"] = difference
    frame["NetRevenueInconsistent"] = inconsistent
    mismatch_count = int(inconsistent.sum())
    if mismatch_count:
        examples = frame.loc[inconsistent, "InvoiceNo"].astype("string").head(5).tolist()
        warnings.append(
            f"Stored NetRevenue lệch định nghĩa GrossRevenue - ReturnValue ở {mismatch_count:,} dòng "
            f"(ví dụ InvoiceNo: {', '.join(examples)}); đã dùng giá trị tính lại."
        )
    frame["NetRevenue"] = derived_net

    # Unknown adjustments and cancelled transactions never enter sales revenue.
    frame["_IsNormalSale"] = valid_sale
    frame["_IsConfirmedReturn"] = confirmed_return
    frame["_IsRevenueEligible"] = valid_sale | confirmed_return
    frame["_QuantitySold"] = frame["Quantity"].where(valid_sale, 0.0).fillna(0.0)
    frame["_NetRevenueForAnalytics"] = frame["NetRevenue"].where(frame["_IsRevenueEligible"], 0.0)
    frame["_GrossRevenueForAnalytics"] = frame["GrossRevenue"].where(valid_sale, 0.0)
    frame["_ReturnValueForAnalytics"] = frame["ReturnValue"].where(confirmed_return, 0.0)

    missing_optional = [column for column in OPTIONAL_DIMENSIONS if column not in frame.columns]
    if missing_optional:
        warnings.append(
            "Thiếu cột tùy chọn: " + ", ".join(missing_optional)
            + ". Các phân tích theo chiều tương ứng sẽ bị giới hạn."
        )
    if not valid_sale.any():
        warnings.append("Không có NORMAL_SALE hợp lệ; KPI đơn hàng và Gross Revenue bằng 0.")
    if frame["LineType"].eq("UNKNOWN_ADJUSTMENT").any():
        warnings.append(
            f"Có {int(frame['LineType'].eq('UNKNOWN_ADJUSTMENT').sum()):,} UNKNOWN_ADJUSTMENT; "
            "các dòng này không được tính vào doanh thu hoặc Return Value."
        )
    return frame, warnings


def resolve_date_window(
    start_date: date,
    end_date: date,
    period_mode: str = "Selected date range",
) -> tuple[date, date]:
    """Return the effective date window shared by every analytics module."""
    start, end = _date_only(start_date), _date_only(end_date)
    if start > end:
        raise ValueError("Ngày bắt đầu phải nhỏ hơn hoặc bằng ngày kết thúc.")
    if period_mode == "Selected date range":
        return start, end
    if period_mode == "Full calendar months":
        month_start = date(start.year, start.month, 1)
        next_month = date(end.year + (end.month == 12), 1 if end.month == 12 else end.month + 1, 1)
        month_end = next_month - timedelta(days=1)
        return month_start, month_end
    raise ValueError("period_mode phải là 'Selected date range' hoặc 'Full calendar months'.")


def filter_by_date(
    frame: pd.DataFrame,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
) -> pd.DataFrame:
    result = frame
    if start_date is not None:
        result = result.loc[result["InvoiceDate"].dt.date >= _date_only(start_date)]
    if end_date is not None:
        result = result.loc[result["InvoiceDate"].dt.date <= _date_only(end_date)]
    return result.copy(deep=True)


def _select_value(frame: pd.DataFrame, column: str, value: str | None) -> pd.DataFrame:
    if value is None or value == "All" or column not in frame.columns:
        return frame
    return frame.loc[frame[column].astype("string").str.strip().eq(str(value))]


def product_dimension(frame: pd.DataFrame) -> str:
    if "Product" in frame.columns and _valid_dimension(frame["Product"]).any():
        return "Product"
    if "StockCode" in frame.columns and _valid_dimension(frame["StockCode"]).any():
        return "StockCode"
    return "Product" if "Product" in frame.columns else "StockCode"


def apply_analytics_filters(frame: pd.DataFrame, filters: AnalyticsFilters) -> pd.DataFrame:
    """Apply the shared filters once; all pages consume the same filtered frame."""
    product_column = product_dimension(frame)
    selected = filter_by_date(frame, filters.start_date, filters.end_date)
    selected = _select_value(selected, "Category", filters.category)
    selected = _select_value(selected, "Country", filters.country)
    selected = _select_value(selected, "CustomerID", filters.customer)
    if filters.product and filters.product != "All":
        selected = _select_value(selected, product_column, filters.product)
    if filters.transaction_type and filters.transaction_type != "All":
        selected = _select_value(selected, "LineType", filters.transaction_type)
    return selected.copy(deep=True)


def _revenue_total(frame: pd.DataFrame) -> float:
    if frame.empty:
        return 0.0
    return float(frame["_NetRevenueForAnalytics"].sum())


def _growth_rate(current: float, previous: float) -> float | None:
    """Return None for a zero/undefined baseline; never return infinity."""
    if not np.isfinite(current) or not np.isfinite(previous) or previous == 0:
        return None
    return (current - previous) / abs(previous) * 100.0


def compare_revenue_period(
    frame: pd.DataFrame,
    start_date: date | datetime,
    end_date: date | datetime,
) -> dict[str, Any]:
    """Full calendar month -> previous full month; otherwise equal-length prior range."""
    start, end = _date_only(start_date), _date_only(end_date)
    if start > end:
        raise ValueError("Ngày bắt đầu phải nhỏ hơn hoặc bằng ngày kết thúc.")
    is_full_month = (
        start.day == 1 and start.year == end.year and start.month == end.month
        and (end + timedelta(days=1)).day == 1
    )
    if is_full_month:
        previous_period = pd.Period(start, freq="M") - 1
        previous_start = previous_period.start_time.date()
        previous_end = previous_period.end_time.date()
    else:
        days = (end - start).days + 1
        previous_start = start - timedelta(days=days)
        previous_end = start - timedelta(days=1)
    current_rows = filter_by_date(frame, start, end)
    previous_rows = filter_by_date(frame, previous_start, previous_end)
    current = _revenue_total(current_rows)
    previous = _revenue_total(previous_rows)
    coverage_start, coverage_end = date_bounds(frame)
    coverage_complete = (
        coverage_start is not None
        and coverage_end is not None
        and coverage_start <= previous_start
        and coverage_end >= end
    )
    growth = _growth_rate(current, previous) if coverage_complete else None
    growth_status = (
        "INCOMPLETE_DATA_COVERAGE" if not coverage_complete
        else "AVAILABLE" if growth is not None
        else "ZERO_BASELINE" if previous == 0
        else "INVALID_BASELINE"
    )
    return {
        "current_revenue": current,
        "previous_revenue": previous,
        "current_gross_revenue": float(current_rows["_GrossRevenueForAnalytics"].sum()),
        "previous_gross_revenue": float(previous_rows["_GrossRevenueForAnalytics"].sum()),
        "current_return_value": float(current_rows["_ReturnValueForAnalytics"].sum()),
        "previous_return_value": float(previous_rows["_ReturnValueForAnalytics"].sum()),
        "growth_rate": growth,
        "growth_available": growth is not None,
        "growth_status": growth_status,
        "coverage_start": coverage_start,
        "coverage_end": coverage_end,
        "coverage_complete": coverage_complete,
        "comparison_policy": "previous full calendar month" if is_full_month else "previous equal-length date range",
        "current_start": start,
        "current_end": end,
        "previous_start": previous_start,
        "previous_end": previous_end,
        "current_period_rows": int(len(current_rows)),
        "previous_period_rows": int(len(previous_rows)),
    }




def executive_kpis(
    frame: pd.DataFrame,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    *,
    comparison_frame: pd.DataFrame | None = None,
) -> dict[str, Any]:
    selected = filter_by_date(frame, start_date, end_date)
    sales = selected.loc[selected["_IsNormalSale"]]
    valid_invoices = sales.loc[_valid_dimension(sales["InvoiceNo"]), "InvoiceNo"].astype("string")
    total_orders = int(valid_invoices.nunique())
    customers = (
        customer_analysis(selected)["total_customers"]
        if "CustomerID" in selected.columns else None
    )
    gross = float(selected["_GrossRevenueForAnalytics"].sum())
    returns = float(selected["_ReturnValueForAnalytics"].sum())
    net = float(selected["_NetRevenueForAnalytics"].sum())
    quantity = float(selected["_QuantitySold"].sum())
    # Match Order Analysis: returns reduce the order value only when the
    # confirmed return is recorded under that same InvoiceNo. A return-only
    # invoice remains part of Net Revenue but is not counted as a sale order.
    average_order_value = order_analysis(selected)["average_order_value"]
    growth = None
    if start_date is not None and end_date is not None:
        growth = compare_revenue_period(
            comparison_frame if comparison_frame is not None else frame,
            start_date,
            end_date,
        )["growth_rate"]
    return {
        "gross_revenue": gross,
        "return_value": returns,
        "net_revenue": net,
        "total_orders": total_orders,
        "total_quantity_sold": quantity,
        "total_customers": customers,
        "average_order_value": average_order_value,
        "revenue_growth_rate": growth,
    }


_PERIOD_RULES = {"Daily": "D", "Weekly": "W-SUN", "Monthly": "M", "Quarterly": "Q", "Yearly": "Y"}


def revenue_trend(
    frame: pd.DataFrame,
    granularity: str = "Monthly",
    *,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
) -> pd.DataFrame:
    """Aggregate displayed values inside the date window; use full month history only for growth context."""
    if granularity not in _PERIOD_RULES:
        raise ValueError(f"Granularity không hợp lệ: {granularity}")
    columns = [
        "Period", "GrossRevenue", "ReturnValue", "NetRevenue", "CumulativeNetRevenue", "QuantitySold",
        "MoMGrowthRate", "YoYGrowthRate", "MoMGrowthStatus",
        "YoYGrowthStatus", "PartialPeriod",
    ]
    history = frame.loc[frame["InvoiceDate"].notna()].copy()
    if history.empty:
        return pd.DataFrame(columns=columns)
    data_start, data_end = date_bounds(frame)
    lower = _date_only(start_date) if start_date is not None else data_start
    upper = _date_only(end_date) if end_date is not None else data_end
    if lower is None or upper is None:
        return pd.DataFrame(columns=columns)
    if lower > upper:
        raise ValueError("Ngày bắt đầu phải nhỏ hơn hoặc bằng ngày kết thúc.")

    selected = filter_by_date(history, lower, upper)
    rule = _PERIOD_RULES[granularity]
    selected["PeriodKey"] = selected["InvoiceDate"].dt.to_period(rule)
    columns_base = ["GrossRevenue", "ReturnValue", "NetRevenue", "QuantitySold"]
    if selected.empty:
        display_periods = pd.period_range(pd.Period(lower, freq=rule), pd.Period(upper, freq=rule), freq=rule)
        grouped = pd.DataFrame(0.0, index=display_periods, columns=columns_base)
    else:
        grouped = selected.groupby("PeriodKey").agg(
            GrossRevenue=("_GrossRevenueForAnalytics", "sum"),
            ReturnValue=("_ReturnValueForAnalytics", "sum"),
            NetRevenue=("_NetRevenueForAnalytics", "sum"),
            QuantitySold=("_QuantitySold", "sum"),
        )
        display_periods = pd.period_range(pd.Period(lower, freq=rule), pd.Period(upper, freq=rule), freq=rule)
        grouped = grouped.reindex(display_periods, fill_value=0.0)

    grouped.index.name = "PeriodKey"
    grouped = grouped.reset_index()
    grouped["Period"] = grouped["PeriodKey"].dt.start_time
    period_starts = grouped["PeriodKey"].map(lambda period: period.start_time.date())
    period_ends = grouped["PeriodKey"].map(lambda period: period.end_time.date())
    grouped["PartialPeriod"] = [
        period_start < lower or period_end > upper
        for period_start, period_end in zip(period_starts, period_ends)
    ]
    grouped["CumulativeNetRevenue"] = grouped["NetRevenue"].cumsum()

    if granularity == "Monthly":
        history["PeriodKey"] = history["InvoiceDate"].dt.to_period("M")
        history_monthly = history.groupby("PeriodKey")["_NetRevenueForAnalytics"].sum()
        all_months = pd.period_range(history_monthly.index.min(), history_monthly.index.max(), freq="M")
        history_monthly = history_monthly.reindex(all_months, fill_value=0.0)
        history_map = history_monthly.to_dict()

        coverage_start, coverage_end = date_bounds(frame)

        def month_growth(period: pd.Period, offset: int, partial: bool) -> tuple[float | None, str]:
            if partial:
                return None, "PARTIAL_PERIOD"
            previous_period = period - offset
            if (
                coverage_start is None or coverage_end is None
                or period.start_time.date() < coverage_start
                or period.end_time.date() > coverage_end
                or previous_period.start_time.date() < coverage_start
                or previous_period.end_time.date() > coverage_end
            ):
                return None, "INCOMPLETE_DATA_COVERAGE"
            if previous_period not in history_map:
                return None, "NO_PREVIOUS_PERIOD"
            previous_value = float(history_map[previous_period])
            if previous_value == 0:
                return None, "ZERO_BASELINE"
            current_value = float(grouped.loc[grouped["PeriodKey"] == period, "NetRevenue"].iloc[0])
            return _growth_rate(current_value, previous_value), "AVAILABLE"

        mom_values: list[float | None] = []
        mom_statuses: list[str] = []
        yoy_values: list[float | None] = []
        yoy_statuses: list[str] = []
        for period, partial in zip(grouped["PeriodKey"], grouped["PartialPeriod"]):
            mom, mom_status = month_growth(period, 1, bool(partial))
            yoy, yoy_status = month_growth(period, 12, bool(partial))
            mom_values.append(mom)
            mom_statuses.append(mom_status)
            yoy_values.append(yoy)
            yoy_statuses.append(yoy_status)
        grouped["MoMGrowthRate"] = mom_values
        grouped["YoYGrowthRate"] = yoy_values
        grouped["MoMGrowthStatus"] = mom_statuses
        grouped["YoYGrowthStatus"] = yoy_statuses
    else:
        grouped["MoMGrowthRate"] = np.nan
        grouped["YoYGrowthRate"] = np.nan
        grouped["MoMGrowthStatus"] = "NOT_APPLICABLE"
        grouped["YoYGrowthStatus"] = "NOT_APPLICABLE"
    return grouped[columns].reset_index(drop=True)


def _eligible_revenue(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[frame["_IsRevenueEligible"]].copy()


def dimension_performance(
    frame: pd.DataFrame,
    dimension: str,
    top_n: int | None = 10,
) -> pd.DataFrame:
    columns = [
        dimension, "GrossRevenue", "ReturnValue", "NetRevenue", "QuantitySold",
        "Orders", "RevenueContribution", "ProductRevenueRank",
    ]
    if dimension not in frame.columns:
        return pd.DataFrame(columns=columns)
    all_revenue = _eligible_revenue(frame)
    if all_revenue.empty:
        return pd.DataFrame(columns=columns)
    source = all_revenue.loc[_valid_dimension(all_revenue[dimension])].copy()
    if source.empty:
        return pd.DataFrame(columns=columns)
    source[dimension] = source[dimension].astype("string").str.strip()
    grouped = source.groupby(dimension, dropna=True).agg(
        GrossRevenue=("_GrossRevenueForAnalytics", "sum"),
        ReturnValue=("_ReturnValueForAnalytics", "sum"),
        NetRevenue=("_NetRevenueForAnalytics", "sum"),
        QuantitySold=("_QuantitySold", "sum"),
    ).reset_index()

    sales = source.loc[source["_IsNormalSale"] & _valid_dimension(source["InvoiceNo"])]
    order_counts = sales.groupby(dimension)["InvoiceNo"].nunique()
    grouped["Orders"] = grouped[dimension].map(order_counts).fillna(0).astype(int)
    denominator = _revenue_total(all_revenue)
    grouped["RevenueContribution"] = (
        grouped["NetRevenue"] / denominator * 100.0 if denominator != 0 else np.nan
    )
    grouped["ProductRevenueRank"] = grouped["NetRevenue"].rank(method="min", ascending=False).astype(int)
    grouped = grouped.sort_values(["NetRevenue", dimension], ascending=[False, True]).reset_index(drop=True)
    if top_n is not None:
        grouped = grouped.head(max(int(top_n), 0)).copy()
    return grouped.reset_index(drop=True)


def product_analysis(frame: pd.DataFrame) -> dict[str, Any]:
    dimension = product_dimension(frame)
    all_products = dimension_performance(frame, dimension, top_n=None)
    ranked = all_products.sort_values(["NetRevenue", dimension], ascending=[False, True]).reset_index(drop=True)
    top_net = ranked.head(10).copy()
    top_gross = ranked.sort_values("GrossRevenue", ascending=False).head(10).copy()
    top_quantity = ranked.sort_values("QuantitySold", ascending=False).head(10).copy()
    bottom_net = ranked.sort_values("NetRevenue", ascending=True).head(10).copy()

    positive = ranked.loc[ranked["NetRevenue"] > 0].copy()
    positive_total = float(positive["NetRevenue"].sum())
    if not positive.empty and positive_total > 0:
        positive["ParetoRevenueShare"] = positive["NetRevenue"] / positive_total
        positive["CumulativeRevenueShare"] = positive["ParetoRevenueShare"].cumsum()
        positive["ParetoCore"] = positive["CumulativeRevenueShare"].shift(fill_value=0) < 0.80
    else:
        positive["ParetoRevenueShare"] = pd.Series(dtype=float)
        positive["CumulativeRevenueShare"] = pd.Series(dtype=float)
        positive["ParetoCore"] = pd.Series(dtype=bool)

    category = dimension_performance(frame, "Category", top_n=None)
    return {
        "dimension": dimension,
        "all_products": ranked,
        "top_net_revenue": top_net,
        "top_gross_revenue": top_gross,
        "top_quantity_sold": top_quantity,
        "bottom_net_revenue": bottom_net,
        "categories": category,
        "pareto": positive,
        "dataset_net_revenue_denominator": _revenue_total(_eligible_revenue(frame)),
        "positive_product_revenue_denominator": positive_total,
    }


def customer_analysis(frame: pd.DataFrame) -> dict[str, Any]:
    empty = pd.DataFrame(columns=[
        "CustomerID", "CustomerRevenue", "GrossRevenue", "ReturnValue",
        "QuantitySold", "Orders", "AverageSpending", "PurchaseFrequency",
        "RevenueContribution",
    ])
    all_sales = frame.loc[
        frame["_IsNormalSale"] & _valid_dimension(frame["InvoiceNo"])
    ] if not frame.empty else frame
    total_orders = int(all_sales["InvoiceNo"].nunique()) if not all_sales.empty else 0
    if "CustomerID" not in frame.columns:
        return {
            "customers": empty, "total_customers": 0, "total_orders": total_orders,
            "customer_attributed_orders": 0, "average_spending": None,
            "purchase_frequency": None, "repeat_customer_rate": None,
            "revenue_denominator": _revenue_total(_eligible_revenue(frame)),
        }
    eligible = _eligible_revenue(frame)
    valid = eligible.loc[_valid_dimension(eligible["CustomerID"])].copy()
    if valid.empty:
        return {
            "customers": empty, "total_customers": 0, "total_orders": total_orders,
            "customer_attributed_orders": 0, "average_spending": None,
            "purchase_frequency": None, "repeat_customer_rate": None,
            "revenue_denominator": _revenue_total(eligible),
        }
    valid["CustomerID"] = valid["CustomerID"].astype("string").str.strip()
    grouped = valid.groupby("CustomerID").agg(
        CustomerRevenue=("_NetRevenueForAnalytics", "sum"),
        GrossRevenue=("_GrossRevenueForAnalytics", "sum"),
        ReturnValue=("_ReturnValueForAnalytics", "sum"),
        QuantitySold=("_QuantitySold", "sum"),
    ).reset_index()
    customer_sales = valid.loc[
        valid["_IsNormalSale"] & _valid_dimension(valid["InvoiceNo"])
    ]
    order_counts = customer_sales.groupby("CustomerID")["InvoiceNo"].nunique()
    grouped["Orders"] = grouped["CustomerID"].map(order_counts).fillna(0).astype(int)
    grouped["AverageSpending"] = grouped["CustomerRevenue"]
    grouped["PurchaseFrequency"] = grouped["Orders"].astype(float)
    denominator = _revenue_total(eligible)
    grouped["RevenueContribution"] = (
        grouped["CustomerRevenue"] / denominator * 100.0 if denominator != 0 else np.nan
    )
    total_customers = int(grouped["CustomerID"].nunique())
    attributed_orders = int(customer_sales["InvoiceNo"].nunique())
    repeated = int((grouped["Orders"] >= 2).sum())
    return {
        "customers": grouped.sort_values("CustomerRevenue", ascending=False).reset_index(drop=True),
        "total_customers": total_customers,
        "total_orders": total_orders,
        "customer_attributed_orders": attributed_orders,
        "average_spending": float(grouped["CustomerRevenue"].sum() / total_customers) if total_customers else None,
        "purchase_frequency": float(attributed_orders / total_customers) if total_customers else None,
        "repeat_customer_rate": float(repeated / total_customers * 100.0) if total_customers else None,
        "revenue_denominator": denominator,
    }


def geographic_analysis(frame: pd.DataFrame) -> dict[str, Any]:
    empty = pd.DataFrame(columns=[
        "Country", "GrossRevenue", "ReturnValue", "NetRevenue",
        "QuantitySold", "Orders", "RevenueContribution",
    ])
    if "Country" not in frame.columns:
        return {"countries": empty, "top_markets": empty.copy(), "revenue_denominator": _revenue_total(_eligible_revenue(frame))}
    countries = dimension_performance(frame, "Country", top_n=None)
    countries = countries.rename(columns={"Country": "Country"})
    return {
        "countries": countries,
        "top_markets": countries.head(10).copy(),
        "revenue_denominator": _revenue_total(_eligible_revenue(frame)),
    }


def order_analysis(frame: pd.DataFrame) -> dict[str, Any]:
    columns = ["InvoiceNo", "OrderRevenue", "GrossRevenue", "ReturnValue", "Items", "OrderDate"]
    if frame.empty:
        empty = pd.DataFrame(columns=columns)
        return {"orders": empty, "total_orders": 0, "average_order_value": None,
                "average_items_per_order": None, "order_frequency": pd.DataFrame(columns=["Period", "Orders"])}
    sales = frame.loc[frame["_IsNormalSale"] & _valid_dimension(frame["InvoiceNo"])].copy()
    if sales.empty:
        empty = pd.DataFrame(columns=columns)
        return {"orders": empty, "total_orders": 0, "average_order_value": None,
                "average_items_per_order": None, "order_frequency": pd.DataFrame(columns=["Period", "Orders"])}
    sales["InvoiceNo"] = sales["InvoiceNo"].astype("string").str.strip()
    orders = sales.groupby("InvoiceNo").agg(
        GrossRevenue=("_GrossRevenueForAnalytics", "sum"),
        Items=("_QuantitySold", "sum"),
        OrderDate=("InvoiceDate", "min"),
    ).reset_index()
    returns = frame.loc[
        frame["_IsConfirmedReturn"] & _valid_dimension(frame["InvoiceNo"]),
        ["InvoiceNo", "_ReturnValueForAnalytics"],
    ].copy()
    returns["InvoiceNo"] = returns["InvoiceNo"].astype("string").str.strip()
    return_by_order = returns.groupby("InvoiceNo")["_ReturnValueForAnalytics"].sum()
    orders["ReturnValue"] = orders["InvoiceNo"].map(return_by_order).fillna(0.0)
    orders["OrderRevenue"] = orders["GrossRevenue"] - orders["ReturnValue"]
    total_orders = int(orders["InvoiceNo"].nunique())
    order_frequency = (
        orders.assign(Period=orders["OrderDate"].dt.to_period("M").dt.start_time)
        .groupby("Period").size().rename("Orders").reset_index()
    )
    return {
        "orders": orders.sort_values("OrderDate").reset_index(drop=True),
        "total_orders": total_orders,
        "average_order_value": float(orders["OrderRevenue"].mean()) if total_orders else None,
        "average_items_per_order": float(orders["Items"].mean()) if total_orders else None,
        "order_frequency": order_frequency,
    }


def export_csv_bytes(frame: pd.DataFrame) -> bytes:
    """Export the supplied current-filter DataFrame using UTF-8 with BOM."""
    export_frame = frame.loc[:, [c for c in frame.columns if not str(c).startswith("_")]].copy()
    return export_frame.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")


def export_tables(
    frame: pd.DataFrame,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
    *,
    comparison_frame: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    products = product_analysis(frame)
    customers = customer_analysis(frame)
    geography = geographic_analysis(frame)
    monthly_source = comparison_frame if comparison_frame is not None else frame
    monthly = revenue_trend(monthly_source, "Monthly", start_date=start_date, end_date=end_date)
    orders = order_analysis(frame)
    return {
        "filtered_analytics_records": frame,
        "monthly_revenue_summary": monthly,
        "product_ranking": products["all_products"],
        "customer_ranking": customers["customers"],
        "country_ranking": geography["countries"],
        "order_ranking": orders["orders"],
    }
