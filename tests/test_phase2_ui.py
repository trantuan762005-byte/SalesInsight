from pathlib import Path

from src.ui.nav_config import NAV_ITEMS
from src.ui.state import get_active_dataset, initialize_session_state, set_page_error, set_page_status

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_navigation_has_seven_unique_pages():
    assert len(NAV_ITEMS) == 7
    ids = [item["id"] for item in NAV_ITEMS]
    assert len(ids) == len(set(ids))
    assert {"overview", "data_management", "sales_analytics", "forecasting", "model_evaluation", "business_insights", "reports"} == set(ids)


def test_session_state_initializes_without_overwriting_existing_filters():
    state = {"filter_category": "Beverages", "active_page": "forecasting"}
    initialize_session_state(state)
    assert state["filter_category"] == "Beverages"
    assert state["active_page"] == "forecasting"
    assert state["datasets"] == []


def test_active_dataset_is_resolved_from_session_state():
    state = {"datasets": [{"id": "ds-1", "name": "Retail"}], "active_dataset_id": "ds-1"}
    assert get_active_dataset(state)["name"] == "Retail"


def test_invalid_active_dataset_is_cleared():
    state = {"datasets": [], "active_dataset_id": "missing"}
    initialize_session_state(state)
    assert state["active_dataset_id"] is None


def test_page_loading_and_error_states_are_supported():
    state = {"page_status": {}, "page_errors": {}}
    set_page_status(state, "overview", "loading")
    assert state["page_status"]["overview"] == "loading"
    set_page_error(state, "overview", "sample failure")
    assert state["page_status"]["overview"] == "error"
    assert state["page_errors"]["overview"] == "sample failure"
    set_page_error(state, "overview", None)
    assert state["page_status"]["overview"] == "idle"
    assert "overview" not in state["page_errors"]


def test_all_seven_page_modules_and_app_entrypoint_exist():
    assert (PROJECT_ROOT / "app.py").is_file()
    page_dir = PROJECT_ROOT / "src" / "ui" / "pages"
    expected = {f"{page_id}.py" for page_id in (
        "overview", "data_management", "sales_analytics", "forecasting",
        "model_evaluation", "business_insights", "reports",
    )}
    assert expected.issubset({path.name for path in page_dir.glob("*.py")})


def test_shared_filters_and_ui_states_are_reusable():
    components = (PROJECT_ROOT / "src" / "ui" / "components.py").read_text(encoding="utf-8")
    for required in ("render_shared_filters", "render_page_feedback", "page_loading", "render_error_state", "render_loading_state", "empty_state"):
        assert required in components


def test_every_screen_uses_page_feedback_and_empty_states():
    page_dir = PROJECT_ROOT / "src" / "ui" / "pages"
    for path in page_dir.glob("*.py"):
        if path.name == "__init__.py":
            continue
        source = path.read_text(encoding="utf-8")
        assert "render_page_feedback" in source, path.name
        assert "empty_state" in source, path.name
