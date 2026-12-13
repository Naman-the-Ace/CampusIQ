"""Limited development-only threshold and OOS-guard calibration."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.decision.confidence_handler import ConfidenceHandler
from src.evaluation.metrics import decision_metrics
from src.utils.helpers import PROJECT_ROOT, json_safe, read_json, sha256_file

REJECT_GRID = (0.24, 0.28, 0.30, 0.32, 0.34, 0.36, 0.38, 0.40)
ANSWER_GRID = (0.46, 0.50, 0.54, 0.58, 0.62)
OOS_MINIMUM_GRID = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
OOS_GAP_GRID = (-0.05, 0.0, 0.03, 0.05, 0.08, 0.10, 0.15)


def _metrics_for_configuration(
    rows: list[dict[str, Any]],
    base_confidence: dict[str, Any],
    reject: float,
    answer: float,
    guard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    confidence = deepcopy(base_confidence)
    confidence["reject_threshold"] = reject
    confidence["answer_threshold"] = answer
    confidence["oos_guard"] = guard or {"enabled": False, "minimum_similarity": None, "minimum_score_gap": None}
    handler = ConfidenceHandler(confidence)
    evaluated = []
    for row in rows:
        decision = handler.decide(row["retrieval_response"])
        evaluated.append({**row, "predicted_action": decision["action"], "suggestions": decision["suggestions"]})
    return decision_metrics(evaluated)


def _calibration_row(reject: float, answer: float, guard: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "reject_threshold": reject,
        "answer_threshold": answer,
        "oos_guard_enabled": bool(guard.get("enabled")),
        "oos_minimum_similarity": guard.get("minimum_similarity"),
        "oos_minimum_score_gap": guard.get("minimum_score_gap"),
        "answer_precision": metrics["overall"]["answer_precision"],
        "answerable_coverage": metrics["answerable"]["coverage"],
        "correct_answer_rate": metrics["answerable"]["correct_answer_rate"],
        "ambiguous_clarification_recall": metrics["ambiguous"]["clarification_recall"],
        "ambiguous_false_answer_rate": metrics["ambiguous"]["false_answer_rate"],
        "oos_rejection_recall": metrics["oos"]["rejection_recall"],
        "oos_false_acceptance_rate": metrics["oos"]["false_acceptance_rate"],
        "oos_rejection_precision": metrics["oos"]["rejection_precision"],
        "macro_f1": metrics["overall"]["macro_f1"],
    }


def _plateau_sizes(rows: list[dict[str, Any]]) -> None:
    by_pair = {(row["reject_threshold"], row["answer_threshold"]): row for row in rows if not row["oos_guard_enabled"]}
    for row in rows:
        if row["oos_guard_enabled"]:
            row["plateau_size"] = 0
            continue
        reject, answer = row["reject_threshold"], row["answer_threshold"]
        neighbours = []
        for r_delta, a_delta in ((0.04, 0), (-0.04, 0), (0, 0.04), (0, -0.04)):
            neighbour = by_pair.get((round(reject + r_delta, 2), round(answer + a_delta, 2)))
            if neighbour:
                neighbours.append(neighbour)
        row["plateau_size"] = 1 + sum(
            neighbour["oos_false_acceptance_rate"] == row["oos_false_acceptance_rate"]
            and neighbour["ambiguous_false_answer_rate"] == row["ambiguous_false_answer_rate"]
            and abs(neighbour["correct_answer_rate"] - row["correct_answer_rate"]) <= 1 / 24
            for neighbour in neighbours
        )


def calibrate(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    from src.evaluation.evaluator import run_development_evaluation

    predictions_path = root / "reports" / "dev_predictions.json"
    if not predictions_path.exists():
        run_development_evaluation(root)
    rows = read_json(predictions_path)
    config_path = root / "config" / "settings.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base = config["confidence"]
    calibration_rows: list[dict[str, Any]] = []
    metrics_by_pair: dict[tuple[float, float], dict[str, Any]] = {}
    disabled_guard = {"enabled": False, "minimum_similarity": None, "minimum_score_gap": None}
    for reject in REJECT_GRID:
        for answer in ANSWER_GRID:
            if answer <= reject:
                continue
            metrics = _metrics_for_configuration(rows, base, reject, answer, disabled_guard)
            metrics_by_pair[(reject, answer)] = metrics
            calibration_rows.append(_calibration_row(reject, answer, disabled_guard, metrics))
    _plateau_sizes(calibration_rows)

    best_oos_false = min(row["oos_false_acceptance_rate"] for row in calibration_rows)
    best_ambiguous_false = min(
        row["ambiguous_false_answer_rate"] for row in calibration_rows
        if row["oos_false_acceptance_rate"] == best_oos_false
    )
    best_correct = max(
        row["correct_answer_rate"] for row in calibration_rows
        if row["oos_false_acceptance_rate"] == best_oos_false
        and row["ambiguous_false_answer_rate"] == best_ambiguous_false
    )
    candidates = [
        row for row in calibration_rows
        if row["oos_false_acceptance_rate"] == best_oos_false
        and row["ambiguous_false_answer_rate"] == best_ambiguous_false
        and row["correct_answer_rate"] == best_correct
    ]
    selected = max(
        candidates,
        key=lambda row: (
            row["plateau_size"], row["answerable_coverage"],
            -abs(row["reject_threshold"] - 0.34) - abs(row["answer_threshold"] - 0.54),
        ),
    )
    reject, answer = selected["reject_threshold"], selected["answer_threshold"]
    baseline_metrics = metrics_by_pair[(reject, answer)]

    guard_candidates: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for minimum in OOS_MINIMUM_GRID:
        for gap in OOS_GAP_GRID:
            guard = {"enabled": True, "minimum_similarity": minimum, "minimum_score_gap": gap}
            metrics = _metrics_for_configuration(rows, base, reject, answer, guard)
            result_row = _calibration_row(reject, answer, guard, metrics)
            result_row["plateau_size"] = 0
            calibration_rows.append(result_row)
            improves_rejection = metrics["oos"]["rejection_recall"] > baseline_metrics["oos"]["rejection_recall"]
            no_harm = (
                metrics["oos"]["false_acceptance_rate"] <= baseline_metrics["oos"]["false_acceptance_rate"]
                and metrics["ambiguous"]["false_answer_rate"] <= baseline_metrics["ambiguous"]["false_answer_rate"]
                and metrics["ambiguous"]["clarification_recall"] >= baseline_metrics["ambiguous"]["clarification_recall"]
                and metrics["answerable"]["correct_answer_rate"] >= baseline_metrics["answerable"]["correct_answer_rate"]
            )
            if improves_rejection and no_harm:
                guard_candidates.append((guard, metrics, result_row))

    if guard_candidates:
        selected_guard, guard_metrics, selected_guard_row = max(
            guard_candidates,
            key=lambda item: (
                -item[1]["oos"]["false_acceptance_rate"],
                item[1]["oos"]["rejection_recall"],
                item[1]["answerable"]["correct_answer_rate"],
                -item[0]["minimum_similarity"], -item[0]["minimum_score_gap"],
            ),
        )
        guard_enabled = True
    else:
        selected_guard = disabled_guard
        guard_metrics = baseline_metrics
        selected_guard_row = selected
        guard_enabled = False

    for row in calibration_rows:
        row["selected_thresholds"] = row is selected
        row["selected_final_configuration"] = row is selected_guard_row
    calibrated_at = datetime.now(timezone.utc).isoformat()
    new_confidence = deepcopy(base)
    new_confidence["reject_threshold"] = reject
    new_confidence["answer_threshold"] = answer
    new_confidence["minimum_score_margin"] = 0.04
    new_confidence["oos_guard"] = selected_guard
    new_confidence["calibration"] = {
        "mode": "hybrid",
        "calibrated_at_utc": calibrated_at,
        "development_sha256": sha256_file(root / "data" / "dev_queries.csv"),
        "weights_fixed": {"semantic": 0.75, "word": 0.15, "character": 0.10},
        "margin_fixed": 0.04,
        "selection_priority": [
            "minimize OOS false acceptance", "minimize ambiguous false-answer rate",
            "maximize correct answer rate", "prefer stable plateau",
        ],
        "oos_guard_enabled_after_ablation": guard_enabled,
    }
    config["confidence"] = new_confidence
    backup_path = config_path.with_suffix(".pre_calibration.yaml")
    if not backup_path.exists():
        shutil.copy2(config_path, backup_path)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=config_path.parent, suffix=".tmp", delete=False) as handle:
            temporary_name = handle.name
            yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, config_path)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)

    config_hash = sha256_file(config_path)
    summary = {
        "status": "completed",
        "calibrated_at_utc": calibrated_at,
        "development_rows": len(rows),
        "selected_thresholds": {"reject": reject, "answer": answer, "minimum_margin": 0.04},
        "selected_oos_guard": selected_guard,
        "guard_enabled_after_ablation": guard_enabled,
        "without_guard": baseline_metrics,
        "with_guard": guard_metrics,
        "configuration_sha256": config_hash,
        "final_test_used_for_calibration": False,
        "search": {
            "reject": REJECT_GRID, "answer": ANSWER_GRID,
            "oos_minimum": OOS_MINIMUM_GRID, "oos_gap": OOS_GAP_GRID,
        },
    }
    reports = root / "reports"
    pd.DataFrame(calibration_rows).to_csv(reports / "calibration_results.csv", index=False)
    (reports / "calibration_summary.json").write_text(json.dumps(json_safe(summary), indent=2), encoding="utf-8")
    (reports / "calibrated_config.json").write_text(json.dumps(json_safe(config), indent=2), encoding="utf-8")
    return summary
