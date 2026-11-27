"""End-to-end Streamlit AppTest smoke test for RetiScan-AI."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parents[1]
APP_PATH = ROOT_DIR / "app.py"


def test_streamlit_app_boots_and_renders_all_pages():
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception, f"App raised exception on startup: {at.exception}"

    # Default page is Retinal Image Analysis
    assert len(at.subheader) > 0
    assert "Retinal Image Analysis" in at.subheader[0].value

    # Switch to Project Overview via top navigation bar
    at.radio[0].set_value("Project Overview").run()
    assert not at.exception, f"Exception on Project Overview: {at.exception}"
    assert any("Project Overview" in s.value for s in at.subheader)

    # Switch to Research Results & Audit via top navigation bar
    at.radio[0].set_value("Research Results & Audit").run()
    assert not at.exception, f"Exception on Research Results & Audit: {at.exception}"
    assert any("Research Results" in s.value for s in at.subheader)
    assert any(
        "Images Available; Ground Truth Missing" in m.value or "Not Configured" in m.value
        for m in at.markdown
    )
