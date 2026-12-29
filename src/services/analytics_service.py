from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_ANALYTICS_COLUMNS = ("InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice")
OPTIONAL_DIMENSIONS = ("Product", "StockCode", "Category", "CustomerID", "Country", "Region")
SUCCESS_STATUS = "SUCCEEDED"


class AnalyticsDataError(ValueError):
    """Raised when a selected ETL output cannot be used for analytics."""


@dataclass(frozen=True)
class AnalyticsDataset:
    dataset: dict[str, Any]
    processing_run: dict[str, Any]
    frame: pd.DataFrame
    warnings: tuple[str, ...] = ()


class AnalyticsService:
    """Read-only facade over Phase 3 Processed Data; never reads Raw Data."""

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
        runs = self.storage.list_etl_runs(dataset_id)
        successful = [
            run for run in runs
            if isinstance(run, dict)
            and run.get("status") == SUCCESS_STATUS
            and run.get("processing_id")
            and str(run.get("dataset_id", dataset_id)) == str(dataset_id)
        ]
        return sorted(
            successful,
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


def prepare_analytics_frame(processed: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate and enrich an in-memory copy; never mutate Processed Data."""
    if not isinstance(processed, pd.DataFrame) or processed.empty:
        raise AnalyticsDataError("Processed Data không phải DataFrame hợp lệ hoặc không có bản ghi.")
    missing = [c for c in REQUIRED_ANALYTICS_COLUMNS if c not in processed.columns]
    if missing:
        raise AnalyticsDataError(
            "Processed Data thiếu trường bắt buộc: " + ", ".join(missing)
            + ". Hãy kiểm tra Column Mapping và chạy lại ETL."
        )

    frame = processed.copy(deep=True)
    warnings: list[str] = []
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], errors="coerce")
    invalid_dates = int(frame["InvoiceDate"].isna().sum())
    if frame["InvoiceDate"].notna().sum() == 0:
        raise AnalyticsDataError("Không có InvoiceDate hợp lệ trong Processed Data.")
    if invalid_dates:
        warnings.append(f"Bỏ qua {invalid_dates:,} dòng có InvoiceDate không hợp lệ.")

    frame["Quantity"] = _numeric(frame["Quantity"])
    frame["UnitPrice"] = _numeric(frame["UnitPrice"])
    if frame["Quantity"].notna().sum() == 0 or frame["UnitPrice"].notna().sum() == 0:
        raise AnalyticsDataError("Quantity hoặc UnitPrice không có giá trị số hợp lệ.")

    if "IsCancelled" in frame:
        cancelled = _boolean(frame["IsCancelled"])
    else:
        invoice = frame["InvoiceNo"].astype("string").str.strip().str.upper()
        cancelled = invoice.str.startswith("C", na=False)
        warnings.append("Thiếu IsCancelled; tạm nhận diện hóa đơn hủy theo tiền tố C.")
    frame["IsCancelled"] = cancelled

    if "LineType" in frame:
        line_type = frame["LineType"].astype("string").fillna("UNKNOWN_ADJUSTMENT").str.upper()
    else:
        line_type = pd.Series("UNKNOWN_ADJUSTMENT", index=frame.index, dtype="string")
        line_type.loc[frame["Quantity"] > 0] = "NORMAL_SALE"
        line_type.loc[frame["IsCancelled"]] = "CANCELLED_TRANSACTION"
        warnings.append(
            "Thiếu LineType; Quantity âm được phân loại UNKNOWN_ADJUSTMENT, không tự coi là hàng trả."
        )
    line_type.loc[frame["IsCancelled"]] = "CANCELLED_TRANSACTION"
    frame["LineType"] = line_type

    if "LineAmount" in frame:
        amount = _numeric(frame["LineAmount"])
    else:
        amount = frame["Quantity"] * frame["UnitPrice"]
        warnings.append("Thiếu LineAmount; tạm tính Quantity × UnitPrice trong bộ nhớ.")
    frame["LineAmount"] = amount

    normal_sale = frame["LineType"].eq("NORMAL_SALE") & ~frame["IsCancelled"]
    confirmed_return = frame["LineType"].eq("RETURN_TRANSACTION") & ~frame["IsCancelled"]

    if "GrossRevenue" in frame:
        gross = _numeric(frame["GrossRevenue"]).fillna(0.0)
    else:
        gross = amount.where(normal_sale, 0.0).clip(lower=0)
        warnings.append("Thiếu GrossRevenue; dựng từ các dòng NORMAL_SALE trong bộ nhớ.")
    frame["GrossRevenue"] = gross.where(normal_sale, 0.0).fillna(0.0)

    if "ReturnValue" in frame:
        returns = _numeric(frame["ReturnValue"]).fillna(0.0)
        if "ReturnValueStatus" in frame:
            status = frame.loc[confirmed_return, "ReturnValueStatus"].astype("string").str.upper()
            if status.eq("NOT_CALCULATED_POLICY_DISABLED").any():
                warnings.append(
                    "ETL đang tắt chính sách tính Return Value; giá trị 0 không đồng nghĩa không có hàng trả."
                )
    else:
        returns = pd.Series(0.0, index=frame.index)
        warnings.append("Thiếu ReturnValue; giá trị trả hàng được để 0 theo chính sách an toàn.")
    frame["ReturnValue"] = returns.where(confirmed_return, 0.0).fillna(0.0)

    derived_net = frame["GrossRevenue"] - frame["ReturnValue"]
    if "NetRevenue" in frame:
        net = _numeric(frame["NetRevenue"])
        frame["NetRevenue"] = net.where(net.notna(), derived_net).fillna(0.0)
    else:
        frame["NetRevenue"] = derived_net
        warnings.append("Thiếu NetRevenue; tạm tính Gross Revenue trừ Return Value trong bộ nhớ.")

    frame["_IsNormalSale"] = normal_sale
    frame["_IsConfirmedReturn"] = confirmed_return
    frame["_QuantitySold"] = frame["Quantity"].where(
        normal_sale & frame["Quantity"].gt(0), 0.0
    ).fillna(0.0)

    missing_optional = [c for c in OPTIONAL_DIMENSIONS if c not in frame.columns]
    if missing_optional:
        warnings.append(
            "Thiếu cột tùy chọn: " + ", ".join(missing_optional)
            + ". Các phân tích theo chiều tương ứng sẽ bị giới hạn."
        )
    if not frame["_IsNormalSale"].any():
        warnings.append("Không có dòng NORMAL_SALE; KPI đơn hàng và doanh thu có thể bằng 0.")
    return frame, warnings


def _as_date(value: date | datetime) -> date:
    return value.date() if isinstance(value, datetime) else value


def filter_by_date(
    frame: pd.DataFrame,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
) -> pd.DataFrame:
    result = frame
    if start_date is not None:
        result = result.loc[result["InvoiceDate"].dt.date >= _as_date(start_date)]
    if end_date is not None:
        result = result.loc[result["InvoiceDate"].dt.date <= _as_date(end_date)]
    return result.copy(deep=True)


def date_bounds(frame: pd.DataFrame) -> tuple[date | None, date | None]:
    values = frame["InvoiceDate"].dropna()
    return (None, None) if values.empty else (values.min().date(), values.max().date())


def _growth(current: float, previous: float) -> float | None:
    return None if previous == 0 or not np.isfinite(previous) else (current - previous) / abs(previous) * 100.0


_PERIODS = {"Daily": "D", "Weekly": "W-SUN", "Monthly": "M", "Quarterly": "Q", "Yearly": "Y"}


def revenue_trend(frame: pd.DataFrame, granularity: str = "Monthly") -> pd.DataFrame:
    if granularity not in _PERIODS:
        raise ValueError(f"Granularity không hợp lệ: {granularity}")
    source = frame.loc[frame["InvoiceDate"].notna()].copy()
    columns = ["Period", "GrossRevenue", "ReturnValue", "NetRevenue", "QuantitySold"]
    if source.empty:
        return pd.DataFrame(columns=columns)
    rule = _PERIODS[granularity]
    source["PeriodKey"] = source["InvoiceDate"].dt.to_period(rule)
    grouped = source.groupby("PeriodKey").agg(
        GrossRevenue=("GrossRevenue", "sum"),
        ReturnValue=("ReturnValue", "sum"),
        NetRevenue=("NetRevenue", "sum"),
        QuantitySold=("_QuantitySold", "sum"),
    )
    periods = pd.period_range(grouped.index.min(), grouped.index.max(), freq=rule)
    grouped = grouped.reindex(periods, fill_value=0.0)
    grouped.index.name = "PeriodKey"
    grouped = grouped.reset_index()
    grouped["Period"] = grouped["PeriodKey"].dt.start_time
    return grouped[columns].sort_values("Period").reset_index(drop=True)


def executive_kpis(
    frame: pd.DataFrame,
    start_date: date | datetime | None = None,
    end_date: date | datetime | None = None,
) -> dict[str, float | int | None]:
    selected = filter_by_date(frame, start_date, end_date)
    sales = selected.loc[selected["_IsNormalSale"]]
    invoice_ids = sales["InvoiceNo"].dropna().astype("string").str.strip()
    orders = int(invoice_ids[invoice_ids.ne("")].nunique())
    customers = None
    if "CustomerID" in sales:
        ids = sales["CustomerID"].dropna().astype("string").str.strip()
        ids = ids[ids.ne("") & ids.str.lower().ne("unknown")]
        customers = int(ids.nunique())

    gross = float(selected["GrossRevenue"].sum())
    returns = float(selected["ReturnValue"].sum())
    net = float(selected["NetRevenue"].sum())
    quantity = float(sales["_QuantitySold"].sum())
    aov = net / orders if orders else None

    first, last = date_bounds(frame)
    full_range = (
        start_date is None or end_date is None
        or (first is not None and last is not None
            and _as_date(start_date) <= first and _as_date(end_date) >= last)
    )
    growth = None
    if full_range:
        monthly = revenue_trend(frame, "Monthly")
        if len(monthly) >= 2:
            growth = _growth(float(monthly.iloc[-1]["NetRevenue"]), float(monthly.iloc[-2]["NetRevenue"]))
    else:
        start, end = _as_date(start_date), _as_date(end_date)
        days = max((end - start).days + 1, 1)
        previous = filter_by_date(frame, start - timedelta(days=days), start - timedelta(days=1))
        growth = _growth(net, float(previous["NetRevenue"].sum()))

    return {
        "gross_revenue": gross,
        "return_value": returns,
        "net_revenue": net,
        "total_orders": orders,
        "total_quantity_sold": quantity,
        "total_customers": customers,
        "average_order_value": aov,
        "revenue_growth_rate": growth,
    }


def dimension_performance(frame: pd.DataFrame, dimension: str, top_n: int = 10) -> pd.DataFrame:
    columns = [dimension, "GrossRevenue", "ReturnValue", "NetRevenue", "QuantitySold", "Orders", "RevenueContribution"]
    if dimension not in frame.columns:
        return pd.DataFrame(columns=columns)
    eligible = frame["_IsNormalSale"] | frame["_IsConfirmedReturn"]
    source = frame.loc[eligible].copy()
    source[dimension] = source[dimension].astype("string").str.strip()
    source = source.loc[
        source[dimension].notna() & source[dimension].ne("")
        & source[dimension].str.lower().ne("unknown")
    ]
    if source.empty:
        return pd.DataFrame(columns=columns)

    grouped = source.groupby(dimension).agg(
        GrossRevenue=("GrossRevenue", "sum"),
        ReturnValue=("ReturnValue", "sum"),
        NetRevenue=("NetRevenue", "sum"),
        QuantitySold=("_QuantitySold", "sum"),
    ).reset_index()
    sales = frame.loc[frame["_IsNormalSale"], [dimension, "InvoiceNo"]].copy()
    sales[dimension] = sales[dimension].astype("string").str.strip()
    order_counts = sales.groupby(dimension)["InvoiceNo"].nunique()
    grouped["Orders"] = grouped[dimension].map(order_counts).fillna(0).astype(int)
    denominator = float(grouped["NetRevenue"].sum())
    grouped["RevenueContribution"] = (
        grouped["NetRevenue"] / denominator * 100.0 if denominator else 0.0
    )
    return grouped.sort_values("NetRevenue", ascending=False).head(max(int(top_n), 1)).reset_index(drop=True)


def revenue_contribution(frame: pd.DataFrame, dimension: str, top_n: int = 10) -> pd.DataFrame:
    return dimension_performance(frame, dimension, top_n)[[dimension, "NetRevenue", "RevenueContribution"]]


def product_performance(frame: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    dimension = "Product" if "Product" in frame.columns else "StockCode"
    return dimension_performance(frame, dimension, top_n)
