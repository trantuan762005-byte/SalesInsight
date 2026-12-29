from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_required_entrypoint_exists():
    assert (PROJECT_ROOT / "app.py").is_file()


def test_all_seven_page_modules_exist():
    page_dir = PROJECT_ROOT / "src" / "ui" / "pages"
    expected = {
        "overview.py",
        "data_management.py",
        "sales_analytics.py",
        "forecasting.py",
        "model_evaluation.py",
        "business_insights.py",
        "reports.py",
    }
    assert expected.issubset({path.name for path in page_dir.glob("*.py")})
