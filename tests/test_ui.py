from __future__ import annotations

import json
import os
import shutil

import pytest
from streamlit.testing.v1 import AppTest

from src.utils.helpers import PROJECT_ROOT

pytestmark = [pytest.mark.ui, pytest.mark.model]
APP_PATH = PROJECT_ROOT / "app.py"


def run_app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=180).run()


def assert_no_unintended_streamlit_object(at: AppTest) -> None:
    for elements in (at.markdown, at.text, at.caption, at.code):
        assert all("DeltaGenerator" not in str(item.value) for item in elements)
        assert all("Creator of Delta protobuf messages" not in str(item.value) for item in elements)


def test_app_starts():
    at = run_app()
    assert len(at.exception) == 0
    assert [tab.label for tab in at.tabs] == ["Student Helpdesk", "Knowledge Base Manager", "Evaluation Dashboard"]


def test_normal_query_returns_one_response():
    at = run_app()
    at.chat_input[0].set_value("When is the last day to submit the UG admission form?").run()
    assert len(at.exception) == 0
    messages = at.session_state["messages"]
    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert_no_unintended_streamlit_object(at)


def test_sample_button_executes_once():
    at = run_app()
    at.button(key="sample_DEV-D01").click().run()
    messages = at.session_state["messages"]
    assert len(messages) == 2
    assert messages[0]["content"] == "When is the last day to submit the UG admission form?"
    assert messages[1]["result"]["action"] == "answer"
    assert len(at.success) == 1
    assert "fictional UG application deadline" in at.success[0].value
    assert_no_unintended_streamlit_object(at)
    assert len(at.exception) == 0


def test_clarification_button_selects_intended_faq():
    at = run_app()
    at.chat_input[0].set_value("What is the last date?").run()
    messages = at.session_state["messages"]
    result = messages[1]["result"]
    assert result["action"] == "clarify"
    assert result["suggestions"]
    assert any("Choose a related FAQ" in item.value for item in at.markdown)
    assert_no_unintended_streamlit_object(at)
    intended = result["suggestions"][0]
    at.button(key=f"clarify_1_{intended['faq_id']}").click().run()
    updated = at.session_state["messages"]
    assert len(updated) == 4
    assert updated[2]["content"] == intended["question"]
    assert_no_unintended_streamlit_object(at)


def test_rejection_state_shows_fallback_without_unintended_object():
    at = run_app()
    at.button(key="sample_DEV-O01").click().run()
    result = at.session_state["messages"][1]["result"]
    assert result["action"] == "reject"
    assert len(at.error) == 1
    assert "reliable answer" in at.error[0].value or "outside" in at.error[0].value
    assert_no_unintended_streamlit_object(at)
    assert len(at.exception) == 0


def test_faq_addition_succeeds_and_new_faq_is_retrievable(tmp_path):
    kb_path = tmp_path / "knowledge_base.json"
    shutil.copy2(PROJECT_ROOT / "data" / "knowledge_base.json", kb_path)
    shutil.copy2(PROJECT_ROOT / "data" / "demo_policy.json", tmp_path / "demo_policy.json")
    previous = os.environ.get("CAMPUSSIQ_KB_PATH")
    os.environ["CAMPUSSIQ_KB_PATH"] = str(kb_path)
    try:
        at = run_app()
        at.selectbox[0].set_value("Campus Facilities")
        at.text_input[0].set_value("Where can students join the robotics club?")
        at.text_area[0].set_value("Students may join the fictional robotics club through the demo student activities desk during the campus activities fair.")
        at.text_input[1].set_value("How do I become a member of the robotics society?")
        at.text_input[2].set_value("Which desk handles robotics club enrolment?")
        at.text_input[3].set_value("robotics")
        at.text_input[4].set_value("club")
        at.text_input[5].set_value("student activities")
        at.text_input[6].set_value("enrolment")
        next(button for button in at.button if button.label == "Validate and add FAQ").click().run()
        assert len(at.exception) == 0
        records = json.loads(kb_path.read_text(encoding="utf-8"))
        assert len(records) == 61
        assert records[-1]["id"] == "FAC011"
        assert any("FAC011" in item.value for item in at.success)
        from app import get_assistant, get_cached_retriever
        response = get_assistant().ask("Where can students join the robotics club?")
        assert response["results"][0]["faq_id"] == "FAC011"
        assert response["action"] == "answer"
        get_cached_retriever.clear()
    finally:
        if previous is None:
            os.environ.pop("CAMPUSSIQ_KB_PATH", None)
        else:
            os.environ["CAMPUSSIQ_KB_PATH"] = previous


def test_evaluation_dashboard_loads_precomputed_results():
    at = run_app()
    assert len(at.exception) == 0
    assert any(item.label == "Top-1 Accuracy" for item in at.metric)
    assert len(at.dataframe) >= 3
    assert any("Evaluated KB SHA-256" in item.value for item in at.code)
