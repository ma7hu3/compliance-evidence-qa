"""The Streamlit app's sidebar, rendered headless (no documents, no model calls)."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest


def test_jev_option_says_documents_go_to_typesafe(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    [box] = [c for c in at.sidebar.checkbox if "Jev" in c.label]
    assert box.value is False
    assert "sent to TypeSafe" in box.help
