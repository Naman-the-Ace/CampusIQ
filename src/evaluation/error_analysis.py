"""Evidence-based incorrect-decision and borderline-case analysis."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation.metrics import ANSWERABLE_TYPES
from src.utils.helpers import PROJECT_ROOT


def _typo_pairs(notes: str) -> list[tuple[str, str]]:
    pairs = []
    for group in re.findall(r"typo:([^;]+)", str(notes)):
        for item in group.split(","):
            if ">" in item:
                source, target = item.strip().split(">", 1)
                pairs.append((source.casefold(), target.casefold()))
    return pairs


def build_error_analysis(rows: list[dict[str, Any]], confidence: dict[str, Any]) -> list[dict[str, Any]]:
    reject = float(confidence["reject_threshold"])
    answer = float(confidence["answer_threshold"])
    output = []
    for row in rows:
        issues: list[str] = []
        suggestions: list[str] = []
        actual_error = False
        top_id = row["results"][0]["faq_id"] if row["results"] else None
        if row["query_type"] in ANSWERABLE_TYPES:
            if top_id != row["expected_faq_id"]:
                actual_error = True
                issues.append("Rank-one FAQ does not match the expected FAQ")
                suggestions.append("Inspect formulation diversity and semantic/lexical component evidence")
            if row["predicted_action"] != "answer":
                actual_error = True
                issues.append(f"Answerable query received {row['predicted_action']} instead of answer")
                suggestions.append("Collect comparable development examples before reconsidering calibrated decision thresholds")
            elif top_id != row["expected_faq_id"]:
                issues.append("Confident answer used an incorrect FAQ")
        elif row["query_type"] == "ambiguous" and row["predicted_action"] != "clarify":
            actual_error = True
            issues.append(f"Ambiguous query received {row['predicted_action']} instead of clarify")
            suggestions.append("Review short-query category dispersion and add independent development ambiguity cases")
        elif row["query_type"] == "out_of_scope" and row["predicted_action"] != "reject":
            actual_error = True
            issues.append(f"Out-of-scope query received {row['predicted_action']} instead of reject")
            suggestions.append("Extend hard-negative development exemplars and review the rejection floor without test tuning")
        if row["query_type"] == "typo":
            corrections = {item["original"].casefold(): item["corrected"].casefold() for item in row.get("corrections", [])}
            for source, target in _typo_pairs(row.get("notes", "")):
                if corrections.get(source) != target:
                    actual_error = True
                    issues.append(f"Typo correction {source!r} did not produce {target!r}")
                    suggestions.append("Review dictionary guarding and unique Damerau-Levenshtein candidates")
        threshold_distance = min(abs(row["top_score"] - reject), abs(row["top_score"] - answer))
        borderline = threshold_distance <= 0.05 or row["margin"] < 0.08
        if borderline:
            issues.append(f"Borderline decision: threshold distance {threshold_distance:.3f}, margin {row['margin']:.3f}")
            if not actual_error:
                suggestions.append("Monitor this near miss and gather additional development evidence near the boundary")
        if not issues:
            continue
        output.append({
            "case_type": "actual_error" if actual_error else "near_miss",
            "query_id": row["query_id"],
            "query": row["query"],
            "query_type": row["query_type"],
            "expected_faq_id": row["expected_faq_id"],
            "predicted_faq_id": top_id,
            "top_score": row["top_score"],
            "second_score": row["second_score"],
            "margin": row["margin"],
            "semantic_score": row["semantic_score"],
            "word_score": row["word_score"],
            "character_score": row["character_score"],
            "hybrid_score": row["hybrid_score"],
            "best_oos_exemplar_cosine": row["best_oos_exemplar_cosine"],
            "best_faq_dense_cosine": row["best_faq_dense_cosine"],
            "expected_action": row["expected_action"],
            "predicted_action": row["predicted_action"],
            "explanation": "; ".join(issues) + ". " + row["decision_reason"],
            "suggested_improvement": "; ".join(dict.fromkeys(suggestions)),
            "threshold_distance": threshold_distance,
        })
    priority = {"actual_error": 0, "near_miss": 1}
    return sorted(output, key=lambda item: (priority[item["case_type"]], item["threshold_distance"], item["margin"], item["query_id"]))


def write_error_analysis(rows: list[dict[str, Any]], confidence: dict[str, Any], root: Path = PROJECT_ROOT) -> dict[str, Any]:
    cases = build_error_analysis(rows, confidence)
    pd.DataFrame(cases).to_csv(root / "reports" / "error_analysis.csv", index=False)
    actual = [case for case in cases if case["case_type"] == "actual_error"]
    near = [case for case in cases if case["case_type"] == "near_miss"]
    return {
        "actual_error_count": len(actual),
        "near_miss_count": len(near),
        "total_cases": len(cases),
        "actual_error_query_ids": [case["query_id"] for case in actual],
        "near_miss_query_ids": [case["query_id"] for case in near],
        "most_informative_query_ids": [case["query_id"] for case in cases[:5]],
        "note": "Near misses are real borderline predictions, not invented failures. All actual errors are included.",
    }
