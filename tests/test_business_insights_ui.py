from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_business_insights_empty_state_and_navigation_without_dataset(monkeypatch, tmp_path):
    from src.storage.factory import get_storage

    monkeypatch.setenv("STORAGE_MODE", "local")
    monkeypatch.setenv("LOCAL_STORAGE_DIR", str(tmp_path / "empty-storage"))
    get_storage.cache_clear()
    try:
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=30)
        assert not at.exception, [exception.message for exception in at.exception]
        buttons = [button for button in at.button if button.key == "nav_business_insights"]
        assert buttons
        buttons[0].click().run(timeout=30)
        assert not at.exception, [exception.message for exception in at.exception]
        assert at.session_state["active_page"] == "business_insights"
        markdown = "\n".join(str(node.value) for node in at.markdown if hasattr(node, "value"))
        assert "No dataset available" in markdown
    finally:
        get_storage.cache_clear()
