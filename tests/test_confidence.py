from __future__ import annotations

from copy import deepcopy

import pytest

from src.config_loader import load_config
from src.decision.confidence_handler import ConfidenceHandler


def synthetic_response(scores, categories=None, intent_tokens=None, oos=0.2, dense=0.4):
    categories = categories or ["Admissions"] * len(scores)
    results = []
    category_best = {}
    category_scores = {}
    for index, (score, category) in enumerate(zip(scores, categories)):
        result = {
            "faq_id": f"ADM{index + 1:03d}", "category": category,
            "question": f"Question {index}", "answer": f"Answer {index}",
            "semantic_score": dense, "word_score": score, "character_score": score,
            "hybrid_score": score, "ranking_score": score, "ranking_score_name": "hybrid",
        }
        results.append(result)
        if score >= category_scores.get(category, -1):
            category_scores[category] = score
            category_best[category] = result
    return {
        "results": results,
        "category_scores": category_scores,
        "category_best_results": category_best,
        "best_oos_exemplar_cosine": oos,
        "best_faq_dense_cosine": dense,
        "preprocessing": {"intent_content_tokens": intent_tokens or ["specific", "college", "question"], "corrections": []},
    }


@pytest.fixture()
def handler():
    return ConfidenceHandler(load_config()["confidence"])


def test_very_low_score_rejects(handler):
    decision = handler.decide(synthetic_response([0.20, 0.10]))
    assert decision["action"] == "reject"
    assert decision["primary_result"] is None


def test_moderate_score_clarifies(handler):
    decision = handler.decide(synthetic_response([0.45, 0.20]))
    assert decision["action"] == "clarify"
    assert "between" in decision["reason"]


def test_strong_answer(handler):
    decision = handler.decide(synthetic_response([0.75, 0.20]))
    assert decision["action"] == "answer"
    assert decision["status_label"] == "High Confidence"
    assert decision["message"] == "Answer 0"


def test_dynamic_cross_category_ambiguity_and_balanced_suggestions(handler):
    response = synthetic_response(
        [0.60, 0.58, 0.57],
        categories=["Admissions", "Scholarships", "Examinations"],
        intent_tokens=["deadline"],
    )
    decision = handler.decide(response)
    assert decision["action"] == "clarify"
    assert "competing categories" in decision["reason"]
    assert len({item["category"] for item in decision["suggestions"]}) == 3


def test_narrow_relevant_margin_clarifies(handler):
    decision = handler.decide(synthetic_response([0.60, 0.58], categories=["Admissions", "Admissions"]))
    assert decision["action"] == "clarify"
    assert "margin" in decision["reason"]


def test_irrelevant_second_result_does_not_block_answer(handler):
    decision = handler.decide(synthetic_response([0.70, 0.20]))
    assert decision["action"] == "answer"
    assert decision["margin"] == pytest.approx(0.50)


def test_oos_guard_rejects_only_when_both_conditions_pass(handler):
    config = deepcopy(handler.config)
    config["oos_guard"] = {"enabled": True, "minimum_similarity": 0.65, "minimum_score_gap": 0.05}
    guarded = ConfidenceHandler(config)
    decision = guarded.decide(synthetic_response([0.60, 0.20], oos=0.75, dense=0.60))
    assert decision["action"] == "reject"
    assert decision["oos_signal"]["triggered"] is True
    below_gap = guarded.decide(synthetic_response([0.60, 0.20], oos=0.75, dense=0.73))
    assert below_gap["action"] == "answer"


def test_disabled_oos_guard_does_not_reject(handler):
    config = deepcopy(handler.config)
    config["oos_guard"]["enabled"] = False
    unguarded = ConfidenceHandler(config)

    decision = unguarded.decide(
        synthetic_response([0.60, 0.20], oos=0.95, dense=0.20)
    )

    assert decision["action"] == "answer"
    assert decision["oos_signal"]["enabled"] is False


def test_long_query_does_not_use_short_query_ambiguity_gate(handler):
    response = synthetic_response(
        [0.70, 0.60], categories=["Admissions", "Scholarships"],
        intent_tokens=["specific", "admission", "deadline"],
    )
    decision = handler.decide(response)
    assert decision["action"] == "answer"


def test_response_schema_and_no_probability_language(handler):
    decision = handler.decide(synthetic_response([0.75, 0.20]))
    expected = {"action", "status_label", "reason", "primary_result", "suggestions", "top_score", "second_score", "margin", "oos_signal", "corrections", "message"}
    assert expected == set(decision)
    assert "probability" not in decision["reason"].casefold()
