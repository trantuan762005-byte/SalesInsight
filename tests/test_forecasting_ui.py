from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.services.forecasting_service import MODEL_LABELS
from src.ui.forecasting_components import dataframe_csv_bytes


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _click_navigation(at: AppTest, page_id: str) -> AppTest:
    matches = [button for button in at.button if button.key == f"nav_{page_id}"]
    assert matches, f"Navigation button not found for {page_id}"
    matches[0].click().run(timeout=30)
    assert not at.exception, [exception.message for exception in at.exception]
    assert at.session_state["active_page"] == page_id
    return at


def test_forecasting_and_model_evaluation_empty_states_render_without_dataset(
    monkeypatch,
    tmp_path,
):
    from src.storage.factory import get_storage

    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("LOCAL_STORAGE_DIR", str(tmp_path / "empty-storage"))
    get_storage.cache_clear()
    try:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
        assert not at.exception, [exception.message for exception in at.exception]

        _click_navigation(at, "forecasting")
        forecast_markdown = "\n".join(
            str(node.value) for node in at.markdown if hasattr(node, "value")
        )
        assert "No dataset available" in forecast_markdown
        assert any(button.key == "forecast_open_data_management" for button in at.button)

        _click_navigation(at, "model_evaluation")
        evaluation_markdown = "\n".join(
            str(node.value) for node in at.markdown if hasattr(node, "value")
        )
        assert "No dataset available" in evaluation_markdown
        assert not at.exception, [exception.message for exception in at.exception]
    finally:
        get_storage.cache_clear()


def test_forecasting_labels_include_all_engine_models():
    expected = {
        "naive",
        "moving_average",
        "ses",
        "holt",
        "holt_winters",
        "arima",
        "sarima",
    }
    assert set(MODEL_LABELS) == expected


def test_forecast_csv_is_utf8_sig():
    import pandas as pd

    payload = dataframe_csv_bytes(pd.DataFrame({
        "Period": ["2025-01-01"],
        "Forecast": [123.45],
    }))
    assert payload.startswith(b"\xef\xbb\xbf")
    assert "123.45" in payload.decode("utf-8-sig")
