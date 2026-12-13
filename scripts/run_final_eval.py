"""Verify frozen inputs and execute the finalized CampusIQ evaluation."""
from __future__ import annotations

import json
import platform
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts.freeze_datasets import verify_dataset_manifest
from src.assistant import CollegeHelpdeskAssistant
from src.config_loader import load_config
from src.decision.confidence_handler import ConfidenceHandler
from src.evaluation.error_analysis import write_error_analysis
from src.evaluation.evaluator import evaluate_dataset, flatten_rows
from src.evaluation.figures import generate_figures
from src.evaluation.metrics import ANSWERABLE_TYPES, evaluate_rows, retrieval_metrics
from src.utils.helpers import json_safe, read_json, sha256_file


def decisions_with_handler(rows, handler):
    output = []
    for row in rows:
        decision = handler.decide(row["retrieval_response"])
        output.append({
            **row,
            "predicted_action": decision["action"],
            "status_label": decision["status_label"],
            "decision_reason": decision["reason"],
            "suggestions": decision["suggestions"],
        })
    return output


def main() -> None:
    manifest = verify_dataset_manifest(ROOT)
    config_path = ROOT / "config" / "settings.yaml"
    calibration = read_json(ROOT / "reports" / "calibration_summary.json")
    actual_config_hash = sha256_file(config_path)
    if calibration["configuration_sha256"] != actual_config_hash:
        raise RuntimeError("Current configuration differs from the frozen calibrated configuration")
    config = load_config(config_path)
    if config["confidence"]["calibration"]["development_sha256"] != manifest["sha256"]["dev_queries.csv"]:
        raise RuntimeError("Calibration development hash differs from the frozen development dataset")

    assistant = CollegeHelpdeskAssistant(config=config, root=ROOT)
    if assistant.kb_hash != manifest["sha256"]["knowledge_base.json"]:
        raise RuntimeError("Loaded KB differs from the frozen KB")

    started = datetime.now(timezone.utc).isoformat()
    base_rows = evaluate_dataset(assistant, ROOT / "data" / "test_queries.csv", mode="hybrid", typo_correction=True)
    full_metrics = evaluate_rows(base_rows)

    without_guard_config = deepcopy(config["confidence"])
    without_guard_config["oos_guard"] = {"enabled": False, "minimum_similarity": None, "minimum_score_gap": None}
    without_guard_rows = decisions_with_handler(base_rows, ConfidenceHandler(without_guard_config))
    without_guard_metrics = evaluate_rows(without_guard_rows)

    answerable_only = ANSWERABLE_TYPES
    dataset_path = ROOT / "data" / "test_queries.csv"
    ablation_rows = {
        "A_word_tfidf": evaluate_dataset(assistant, dataset_path, mode="tfidf", decision=False, query_types=answerable_only),
        "B_sentence_embeddings": evaluate_dataset(assistant, dataset_path, mode="dense", decision=False, query_types=answerable_only),
        "C_hybrid_without_typo": evaluate_dataset(assistant, dataset_path, mode="hybrid", typo_correction=False, decision=False, query_types=answerable_only),
    }
    retrieval_ablation = {
        "A_word_tfidf": retrieval_metrics(ablation_rows["A_word_tfidf"]),
        "B_sentence_embeddings": retrieval_metrics(ablation_rows["B_sentence_embeddings"]),
        "C_hybrid_without_typo": retrieval_metrics(ablation_rows["C_hybrid_without_typo"]),
        "D_hybrid_with_typo": retrieval_metrics(base_rows),
        "diagnostic_character_tfidf": retrieval_metrics(
            evaluate_dataset(assistant, dataset_path, mode="char", decision=False, query_types=answerable_only)
        ),
    }
    error_summary = write_error_analysis(base_rows, config["confidence"], ROOT)
    summary = {
        "status": "completed",
        "started_at_utc": started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": {
            "split": "frozen_final_test",
            "n": len(base_rows),
            "answerable_n": 36,
            "ambiguous_n": 12,
            "out_of_scope_n": 12,
            "knowledge_base_sha256": assistant.kb_hash,
            "configuration_sha256": actual_config_hash,
            "python": sys.version,
            "platform": platform.platform(),
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "device": "cpu",
            "final_test_used_for_calibration": False,
        },
        "evaluation_configuration": config,
        "dataset_manifest": manifest,
        "full_system": full_metrics,
        "retrieval": full_metrics["retrieval"],
        "answerable": full_metrics["answerable"],
        "ambiguous": full_metrics["ambiguous"],
        "oos": full_metrics["oos"],
        "overall": full_metrics["overall"],
        "wilson_95": full_metrics["wilson_95"],
        "ablation": {
            "descriptions": {
                "A_word_tfidf": "Word TF-IDF only",
                "B_sentence_embeddings": "Sentence embeddings only",
                "C_hybrid_without_typo": "Hybrid without typo correction",
                "D_hybrid_with_typo": "Hybrid with typo correction",
                "diagnostic_character_tfidf": "Character TF-IDF diagnostic",
                "E_full_system": "Calibrated hybrid decision system with selected OOS guard",
            },
            "retrieval": retrieval_ablation,
            "decision": {
                "with_oos_guard": full_metrics,
                "without_oos_guard": without_guard_metrics,
            },
        },
        "error_analysis": error_summary,
    }
    reports = ROOT / "reports"
    pd.DataFrame(flatten_rows(base_rows)).to_csv(reports / "evaluation_results.csv", index=False)
    (reports / "final_predictions.json").write_text(json.dumps(json_safe(base_rows), indent=2), encoding="utf-8")
    (reports / "results_summary.json").write_text(json.dumps(json_safe(summary), indent=2), encoding="utf-8")
    evaluation_config = {
        "executed_at_utc": started,
        "configuration_sha256": actual_config_hash,
        "configuration": config,
        "dataset_sha256": manifest["sha256"],
        "dataset_frozen_at_utc": manifest["frozen_at_utc"],
        "calibration_sha256": sha256_file(reports / "calibration_summary.json"),
        "command": "python scripts/run_final_eval.py",
        "test_revision_used": False,
    }
    (reports / "evaluation_config.json").write_text(json.dumps(json_safe(evaluation_config), indent=2), encoding="utf-8")
    summary["figures"] = generate_figures(summary, base_rows, ROOT)
    (reports / "results_summary.json").write_text(json.dumps(json_safe(summary), indent=2), encoding="utf-8")
    print(json.dumps({
        "status": summary["status"],
        "retrieval": summary["retrieval"],
        "answerable": summary["answerable"],
        "ambiguous": summary["ambiguous"],
        "oos": summary["oos"],
        "overall": summary["overall"],
        "error_analysis": summary["error_analysis"],
    }, indent=2))


if __name__ == "__main__":
    main()
