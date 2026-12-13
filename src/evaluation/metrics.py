"""Retrieval and decision metrics with explicit zero-denominator handling."""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Iterable

ANSWERABLE_TYPES = {"direct", "paraphrase", "typo"}
ACTIONS = ("answer", "clarify", "reject")


def safe_divide(numerator: float, denominator: float) -> float | None:
    return float(numerator) / denominator if denominator else None


def precision_recall_f1(true_positive: int, predicted_positive: int, actual_positive: int) -> dict[str, float | None]:
    precision = safe_divide(true_positive, predicted_positive)
    recall = safe_divide(true_positive, actual_positive)
    f1 = safe_divide(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None
    return {"precision": precision, "recall": recall, "f1": f1}


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> dict[str, Any]:
    if total == 0:
        return {"lower": None, "upper": None, "successes": successes, "n": total}
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    adjustment = z * math.sqrt((proportion * (1 - proportion) + z * z / (4 * total)) / total) / denominator
    return {
        "lower": max(0.0, centre - adjustment),
        "upper": min(1.0, centre + adjustment),
        "successes": successes,
        "n": total,
    }


def retrieval_metrics(rows: list[dict[str, Any]], _include_cohorts: bool = True) -> dict[str, Any]:
    answerable = [row for row in rows if row["query_type"] in ANSWERABLE_TYPES]
    output: dict[str, Any] = {"n": len(answerable)}
    for k in (1, 2, 3):
        hits = sum(
            row["expected_faq_id"] in [result["faq_id"] for result in row["results"][:k]]
            for row in answerable
        )
        output[f"recall_at_{k}"] = safe_divide(hits, len(answerable))
    top1_hits = sum(
        bool(row["results"]) and row["results"][0]["faq_id"] == row["expected_faq_id"]
        for row in answerable
    )
    category_hits = sum(
        bool(row["results"]) and row["results"][0]["category"] == row["expected_category"]
        for row in answerable
    )
    reciprocal_ranks = []
    for row in answerable:
        ids = [result["faq_id"] for result in row["results"][:3]]
        reciprocal_ranks.append(1 / (ids.index(row["expected_faq_id"]) + 1) if row["expected_faq_id"] in ids else 0.0)
    output.update({
        "top1_accuracy": safe_divide(top1_hits, len(answerable)),
        "category_accuracy": safe_divide(category_hits, len(answerable)),
        "mrr_at_3": safe_divide(sum(reciprocal_ranks), len(answerable)),
        "top1_correct": top1_hits,
        "category_correct": category_hits,
    })
    by_type: dict[str, Any] = {}
    if _include_cohorts:
        for query_type in sorted(ANSWERABLE_TYPES):
            cohort = [row for row in answerable if row["query_type"] == query_type]
            by_type[query_type] = retrieval_metrics(cohort, _include_cohorts=False) if cohort else {"n": 0}
    output["by_query_type"] = by_type
    return output


def _expected_action(row: dict[str, Any]) -> str:
    return "answer" if row["query_type"] in ANSWERABLE_TYPES else ("clarify" if row["query_type"] == "ambiguous" else "reject")


def decision_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["query_type"] in ANSWERABLE_TYPES]
    ambiguous = [row for row in rows if row["query_type"] == "ambiguous"]
    oos = [row for row in rows if row["query_type"] == "out_of_scope"]
    answered = [row for row in answerable if row["predicted_action"] == "answer"]
    correct_answers = sum(
        row["predicted_action"] == "answer" and row["results"] and row["results"][0]["faq_id"] == row["expected_faq_id"]
        for row in answerable
    )
    ambiguous_clarify = sum(row["predicted_action"] == "clarify" for row in ambiguous)
    ambiguous_answer = sum(row["predicted_action"] == "answer" for row in ambiguous)
    candidate_hits = 0
    expected_category_recalls = []
    for row in ambiguous:
        expected = set(filter(None, row.get("expected_candidate_categories", "").split("|")))
        suggested = {item["category"] for item in row.get("suggestions", [])}
        candidate_hits += bool(expected & suggested)
        expected_category_recalls.append(len(expected & suggested) / len(expected) if expected else 0.0)
    oos_rejects = sum(row["predicted_action"] == "reject" for row in oos)
    oos_answered = sum(row["predicted_action"] == "answer" for row in oos)
    all_rejects = sum(row["predicted_action"] == "reject" for row in rows)
    oos_prf = precision_recall_f1(oos_rejects, all_rejects, len(oos))
    by_difficulty = {}
    for difficulty in ("easy", "hard"):
        cohort = [row for row in oos if row.get("difficulty") == difficulty]
        rejected = sum(row["predicted_action"] == "reject" for row in cohort)
        by_difficulty[difficulty] = {
            "n": len(cohort), "rejection_recall": safe_divide(rejected, len(cohort)),
            "false_acceptance_rate": safe_divide(sum(row["predicted_action"] == "answer" for row in cohort), len(cohort)),
        }

    confusion = {expected: {predicted: 0 for predicted in ACTIONS} for expected in ACTIONS}
    for row in rows:
        confusion[_expected_action(row)][row["predicted_action"]] += 1
    class_metrics = {}
    for action in ACTIONS:
        true_positive = confusion[action][action]
        predicted_positive = sum(confusion[expected][action] for expected in ACTIONS)
        actual_positive = sum(confusion[action].values())
        class_metrics[action] = precision_recall_f1(true_positive, predicted_positive, actual_positive)
    f1_values = [class_metrics[action]["f1"] for action in ACTIONS]
    macro_f1 = sum(f1_values) / 3 if all(value is not None for value in f1_values) else None

    return {
        "answerable": {
            "n": len(answerable),
            "coverage": safe_divide(len(answered), len(answerable)),
            "answered": len(answered),
            "correct_answer_rate": safe_divide(correct_answers, len(answerable)),
            "correct_answers": correct_answers,
        },
        "ambiguous": {
            "n": len(ambiguous),
            "clarification_recall": safe_divide(ambiguous_clarify, len(ambiguous)),
            "false_answer_rate": safe_divide(ambiguous_answer, len(ambiguous)),
            "candidate_category_hit_rate": safe_divide(candidate_hits, len(ambiguous)),
            "expected_category_recall_in_suggestions": safe_divide(sum(expected_category_recalls), len(ambiguous)),
        },
        "oos": {
            "n": len(oos),
            "rejection_recall": oos_prf["recall"],
            "false_acceptance_rate": safe_divide(oos_answered, len(oos)),
            "rejection_precision": oos_prf["precision"],
            "rejection_f1": oos_prf["f1"],
            "rejected": oos_rejects,
            "all_predicted_rejects": all_rejects,
            "by_difficulty": by_difficulty,
        },
        "overall": {
            "n": len(rows),
            "answer_precision": class_metrics["answer"]["precision"],
            "answer_recall": class_metrics["answer"]["recall"],
            "answer_f1": class_metrics["answer"]["f1"],
            "clarification_precision": class_metrics["clarify"]["precision"],
            "clarification_recall": class_metrics["clarify"]["recall"],
            "clarification_f1": class_metrics["clarify"]["f1"],
            "rejection_precision": class_metrics["reject"]["precision"],
            "rejection_recall": class_metrics["reject"]["recall"],
            "rejection_f1": class_metrics["reject"]["f1"],
            "macro_f1": macro_f1,
            "class_metrics": class_metrics,
            "confusion_matrix": confusion,
        },
    }


def wilson_for_metrics(rows: list[dict[str, Any]], metrics: dict[str, Any]) -> dict[str, Any]:
    answerable = [row for row in rows if row["query_type"] in ANSWERABLE_TYPES]
    ambiguous = [row for row in rows if row["query_type"] == "ambiguous"]
    oos = [row for row in rows if row["query_type"] == "out_of_scope"]
    top1 = metrics["retrieval"]["top1_correct"]
    recall3 = sum(row["expected_faq_id"] in [item["faq_id"] for item in row["results"][:3]] for row in answerable)
    predicted_answer = [row for row in rows if row["predicted_action"] == "answer"]
    true_answer_class = sum(row["query_type"] in ANSWERABLE_TYPES for row in predicted_answer)
    all_rejects = [row for row in rows if row["predicted_action"] == "reject"]
    true_rejects = sum(row["query_type"] == "out_of_scope" for row in all_rejects)
    values = {
        "top1_accuracy": (top1, len(answerable)),
        "recall_at_3": (recall3, len(answerable)),
        "category_accuracy": (metrics["retrieval"]["category_correct"], len(answerable)),
        "answerable_coverage": (metrics["answerable"]["answered"], len(answerable)),
        "correct_answer_rate": (metrics["answerable"]["correct_answers"], len(answerable)),
        "answer_precision": (true_answer_class, len(predicted_answer)),
        "clarification_recall": (sum(row["predicted_action"] == "clarify" for row in ambiguous), len(ambiguous)),
        "oos_rejection_recall": (sum(row["predicted_action"] == "reject" for row in oos), len(oos)),
        "oos_rejection_precision": (true_rejects, len(all_rejects)),
    }
    return {name: wilson_interval(successes, total) for name, (successes, total) in values.items()}


def evaluate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    retrieval = retrieval_metrics(rows)
    decisions = decision_metrics(rows)
    metrics = {"retrieval": retrieval, **decisions}
    metrics["wilson_95"] = wilson_for_metrics(rows, metrics)
    return metrics
