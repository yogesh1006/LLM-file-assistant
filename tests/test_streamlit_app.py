"""Dashboard interactions using an in-memory index and scripted tool calls."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from test_matching_agent import Index, ScriptedModel, SEARCH


def dashboard(monkeypatch, tmp_path):
    monkeypatch.setattr("matching_agent.open_index", Index)
    monkeypatch.setattr("resume_rag.INDEX", tmp_path)
    (tmp_path / "active.txt").touch()
    source = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    return AppTest.from_file(str(source), default_timeout=20).run()


def test_screen_review_and_reset(monkeypatch, tmp_path):
    app = dashboard(monkeypatch, tmp_path)
    assert app.metric[1].value == "3"
    app.chat_input[0].set_value("Add SQL").run()
    assert app.metric[1].value == "2"
    app.button[0].click().run()
    assert app.segmented_control[0].value == "Candidates"
    app.segmented_control[0].set_value("Compare").run()
    assert len(app.multiselect[0].value) == 2
    app.segmented_control[0].set_value("Reports").run()
    app.radio(key="round").set_value("Final recommendations").run()
    assert any("Recommendation for human review" in t.value for t in app.text)
    app.radio[1].set_value("Advance").run()
    assert "Advance" in app.session_state["reviews"].values()
    next(b for b in app.button if b.label == "New chat").click().run()
    assert not app.exception
    assert not app.session_state["turns"]


def test_model_switch_and_cancel_save(monkeypatch, tmp_path):
    model = ScriptedModel(SEARCH, ("SaveReport", {"filename": "demo.md"}), "Cancelled")
    monkeypatch.setattr("rag_answers.chat_model", lambda **settings: model)
    app = dashboard(monkeypatch, tmp_path)
    app.radio(key="mode").set_value("LLM").run()
    assert not model.prompts
    app.chat_input[0].set_value("Find React candidates and save the results").run()
    assert app.session_state["confirm"]
    next(b for b in app.button if b.label == "Cancel").click().run()
    assert not app.exception
    assert app.session_state["turns"][-1][1] == "Cancelled"
