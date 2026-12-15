"""Smoke test: the Streamlit demo starts on the committed results and every tab renders."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app" / "streamlit_app.py"
NEEDED = ["final_test_metrics.csv", "final_test_predictions.parquet", "shap_final_test.parquet"]

pytest.importorskip("streamlit")
pytestmark = pytest.mark.skipif(
    not all((ROOT / "results" / f).exists() for f in NEEDED), reason="final results not present"
)


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP), default_timeout=120).run()


def test_app_renders_all_tabs_without_errors():
    at = _app()
    assert not at.exception
    assert not at.error
    assert [t.label for t in at.tabs] == ["📈 Модель", "🔍 SHAP-профіль", "💡 Поради", "🎬 Відео"]


@pytest.mark.parametrize("mode", ["з SHAP-профілем", "усіх"])
def test_app_other_creators_and_new_video(mode):
    at = _app()
    at.sidebar.radio[0].set_value(mode).run()
    options = at.sidebar.selectbox[0].options
    for opt in (options[0], options[-1]):
        at.sidebar.selectbox[0].set_value(opt).run()
        at.button[0].click().run()
        assert not at.exception
        assert not at.error
