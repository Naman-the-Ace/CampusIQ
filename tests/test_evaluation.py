from __future__ import annotations

from src.evaluation.metrics import evaluate_rows, precision_recall_f1, wilson_interval


def synthetic_row(query_id, query_type, expected="ADM001", predicted="ADM001", action="answer", category="Admissions", difficulty=""):
    return {
        "query_id": query_id, "query_type": query_type,
        "expected_faq_id": expected if query_type in {"direct", "paraphrase", "typo"} else "",
        "expected_category": category if query_type in {"direct", "paraphrase", "typo"} else "",
        "expected_candidate_categories": "Admissions|Scholarships" if query_type == "ambiguous" else "",
        "expected_action": "answer" if query_type in {"direct", "paraphrase", "typo"} else ("clarify" if query_type == "ambiguous" else "reject"),
        "difficulty": difficulty,
        "results": [{"faq_id": predicted, "category": category}],
        "predicted_action": action,
        "suggestions": [{"faq_id": "SCH001", "category": "Scholarships"}],
    }


def test_retrieval_and_decision_metrics_are_separate():
    rows = [
        synthetic_row("A", "direct"),
        synthetic_row("B", "paraphrase", action="clarify"),
        synthetic_row("C", "ambiguous", predicted="SCH001", action="clarify", category="Scholarships"),
        synthetic_row("D", "out_of_scope", predicted="ADM002", action="reject"),
    ]
    metrics = evaluate_rows(rows)
    assert metrics["retrieval"]["n"] == 2
    assert metrics["retrieval"]["top1_accuracy"] == 1.0
    assert metrics["answerable"]["coverage"] == 0.5
    assert metrics["answerable"]["correct_answer_rate"] == 0.5
    assert metrics["ambiguous"]["clarification_recall"] == 1.0
    assert metrics["oos"]["rejection_recall"] == 1.0


def test_oos_rejection_precision_uses_all_predicted_rejects():
    rows = [
        synthetic_row("A", "out_of_scope", action="reject"),
        synthetic_row("B", "direct", action="reject"),
    ]
    metrics = evaluate_rows(rows)
    assert metrics["oos"]["all_predicted_rejects"] == 2
    assert metrics["oos"]["rejection_precision"] == 0.5


def test_zero_denominator_is_null_not_invented_number():
    metrics = precision_recall_f1(0, 0, 2)
    assert metrics["precision"] is None
    assert metrics["recall"] == 0.0
    assert metrics["f1"] is None


def test_wilson_interval_contains_proportion():
    interval = wilson_interval(6, 12)
    assert interval["lower"] < 0.5 < interval["upper"]
    assert interval["n"] == 12
    assert wilson_interval(0, 0)["lower"] is None
