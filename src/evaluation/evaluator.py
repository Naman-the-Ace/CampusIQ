"""Shared dataset execution and per-query result persistence."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.assistant import CollegeHelpdeskAssistant
from src.evaluation.metrics import evaluate_rows
from src.utils.helpers import PROJECT_ROOT, json_safe, read_json, sha256_file


def evaluate_dataset(
    assistant: CollegeHelpdeskAssistant,
    dataset_path: Path,
    mode: str = "hybrid",
    typo_correction: bool = True,
    decision: bool = True,
    query_types: set[str] | None = None,
    confidence_handler: Any | None = None,
) -> list[dict[str, Any]]:
    frame = pd.read_csv(dataset_path, keep_default_na=False)
    rows: list[dict[str, Any]] = []
    handler = confidence_handler or assistant.confidence_handler
    for record in frame.to_dict(orient="records"):
        if query_types and record["query_type"] not in query_types:
            continue
        response = assistant.retrieve(
            record["query"], mode=mode, top_k=3, typo_correction=typo_correction,
        )
        decision_result = handler.decide(response) if decision else None
        results = response["results"]
        top = results[0] if results else {}
        second = results[1] if len(results) > 1 else {}
        row = {
            **record,
            "mode": mode,
            "typo_correction_enabled": typo_correction,
            "results": results,
            "retrieval_response": response,
            "predicted_action": decision_result["action"] if decision_result else "not_evaluated",
            "status_label": decision_result["status_label"] if decision_result else "Retrieval Only",
            "decision_reason": decision_result["reason"] if decision_result else "No decision requested",
            "suggestions": decision_result["suggestions"] if decision_result else [],
            "predicted_faq_id": top.get("faq_id"),
            "predicted_category": top.get("category"),
            "top_score": float(top.get("ranking_score", 0.0)),
            "second_score": float(second.get("ranking_score", 0.0)),
            "margin": float(top.get("ranking_score", 0.0) - second.get("ranking_score", 0.0)),
            "semantic_score": top.get("semantic_score"),
            "word_score": top.get("word_score"),
            "character_score": top.get("character_score"),
            "hybrid_score": top.get("hybrid_score"),
            "best_oos_exemplar_cosine": response["best_oos_exemplar_cosine"],
            "best_faq_dense_cosine": response["best_faq_dense_cosine"],
            "corrected_query": response["preprocessing"]["corrected_query"],
            "corrections": response["preprocessing"]["corrections"],
            "intent_content_tokens": response["preprocessing"]["intent_content_tokens"],
        }
        rows.append(row)
    return rows


def flatten_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    flattened = []
    for row in rows:
        results = row["results"]
        output = {
            key: value for key, value in row.items()
            if key not in {"results", "retrieval_response", "suggestions", "corrections", "intent_content_tokens"}
        }
        output.update({
            "result_faq_ids": "|".join(item["faq_id"] for item in results),
            "result_categories": "|".join(item["category"] for item in results),
            "suggestion_faq_ids": "|".join(item["faq_id"] for item in row.get("suggestions", [])),
            "suggestion_categories": "|".join(item["category"] for item in row.get("suggestions", [])),
            "corrections_json": json.dumps(json_safe(row.get("corrections", [])), ensure_ascii=False),
            "intent_content_tokens": "|".join(row.get("intent_content_tokens", [])),
            "results_json": json.dumps(json_safe(results), ensure_ascii=False),
        })
        flattened.append(output)
    return flattened


def write_prediction_files(root: Path, split: str, rows: list[dict[str, Any]], metrics: dict[str, Any]) -> None:
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    pd.DataFrame(flatten_rows(rows)).to_csv(reports / f"{split}_evaluation_results.csv", index=False)
    serializable_rows = json_safe(rows)
    (reports / f"{split}_predictions.json").write_text(json.dumps(serializable_rows, indent=2), encoding="utf-8")
    (reports / f"{split}_results_summary.json").write_text(json.dumps(json_safe(metrics), indent=2), encoding="utf-8")


def run_development_evaluation(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    config_path = root / "config" / "settings.yaml"
    assistant = CollegeHelpdeskAssistant(config_path=config_path, root=root)
    rows = evaluate_dataset(assistant, root / "data" / "dev_queries.csv")
    metrics = evaluate_rows(rows)
    metrics["metadata"] = {
        "split": "development",
        "n": len(rows),
        "knowledge_base_sha256": assistant.kb_hash,
        "configuration_sha256": sha256_file(config_path),
        "mode": "hybrid",
        "typo_correction": True,
    }
    write_prediction_files(root, "dev", rows, metrics)
    return metrics
