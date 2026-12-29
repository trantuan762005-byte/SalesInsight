from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

DEFAULT_STATE: dict[str, Any] = {
    "active_page": "overview",
    "active_dataset_id": None,
    "datasets": [],
    "page_status": {},
    "page_errors": {},
    "filter_date_preset": "All available dates",
    "filter_category": "All categories",
    "filter_product": "All products",
    "filter_region": "All regions",
}


def initialize_session_state(state: MutableMapping[str, Any]) -> None:
    """Initialize UI state without overwriting user selections on reruns."""
    for key, value in DEFAULT_STATE.items():
        if key not in state:
            state[key] = value.copy() if isinstance(value, (dict, list)) else value
    dataset_ids = {
        str(dataset.get("id"))
        for dataset in state.get("datasets", [])
        if isinstance(dataset, dict) and dataset.get("id") is not None
    }
    active_id = state.get("active_dataset_id")
    if active_id is not None and str(active_id) not in dataset_ids:
        state["active_dataset_id"] = None


def get_active_dataset(state: MutableMapping[str, Any]) -> dict[str, Any] | None:
    active_id = state.get("active_dataset_id")
    if active_id is None:
        return None
    for dataset in state.get("datasets", []):
        if isinstance(dataset, dict) and str(dataset.get("id")) == str(active_id):
            return dataset
    return None


def set_page_status(state: MutableMapping[str, Any], page_id: str, status: str) -> None:
    if status not in {"idle", "loading", "error", "ready"}:
        raise ValueError(f"Unsupported page status: {status}")
    statuses = dict(state.get("page_status", {}))
    statuses[page_id] = status
    state["page_status"] = statuses


def set_page_error(state: MutableMapping[str, Any], page_id: str, message: str | None) -> None:
    errors = dict(state.get("page_errors", {}))
    if message:
        errors[page_id] = message
        set_page_status(state, page_id, "error")
    else:
        errors.pop(page_id, None)
        set_page_status(state, page_id, "idle")
    state["page_errors"] = errors
