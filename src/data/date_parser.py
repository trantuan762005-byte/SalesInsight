from __future__ import annotations

import re

import pandas as pd

_NUMERIC_DATE_RE = re.compile(r"^\s*(\d{1,2})[./-](\d{1,2})[./-](\d{4})\s*$")


def ambiguous_date_mask(values: pd.Series) -> pd.Series:
    """Identify textual dates that can validly represent either D/M or M/D."""
    def is_ambiguous(value: object) -> bool:
        if value is None or pd.isna(value) or isinstance(value, pd.Timestamp):
            return False
        match = _NUMERIC_DATE_RE.match(str(value))
        if not match:
            return False
        first, second, _year = (int(part) for part in match.groups())
        return 1 <= first <= 12 and 1 <= second <= 12 and first != second

    return values.map(is_ambiguous).astype(bool)


def parse_date_series(values: pd.Series, *, dayfirst: bool = True) -> pd.Series:
    """Parse mixed date formats with an explicit day-first/month-first preference."""
    try:
        return pd.to_datetime(values, errors="coerce", dayfirst=dayfirst, format="mixed")
    except TypeError:
        return pd.to_datetime(values, errors="coerce", dayfirst=dayfirst)


def date_parse_configuration(
    *, dayfirst: bool, ambiguous_policy: str = "warn_use_preference"
) -> dict[str, object]:
    if ambiguous_policy not in {"warn_use_preference", "reject_ambiguous"}:
        raise ValueError("ambiguous_policy must be 'warn_use_preference' or 'reject_ambiguous'")
    return {
        "date_order": "dayfirst" if dayfirst else "monthfirst",
        "dayfirst": bool(dayfirst),
        "ambiguous_policy": ambiguous_policy,
        "ambiguous_policy_description": (
            "Parse using the selected date order and record a quality warning"
            if ambiguous_policy == "warn_use_preference"
            else "Treat ambiguous textual dates as invalid"
        ),
    }
