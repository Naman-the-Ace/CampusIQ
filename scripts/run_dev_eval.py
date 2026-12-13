"""Run development evaluation or the pre-freeze KB self-consistency audit."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config_loader import load_config
from src.retrieval.hybrid_retriever import HybridRetriever
from src.utils.helpers import json_safe


def self_consistency_only() -> dict:
    config = load_config(ROOT / "config" / "settings.yaml")
    retriever = HybridRetriever.from_project(config, ROOT)
    report = retriever.self_consistency_audit()
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "kb_self_consistency.json").write_text(json.dumps(json_safe(report), indent=2), encoding="utf-8")
    fieldnames = ["faq_id", "formulation", "predicted_faq_id", "rank_one", "top_score", "second_faq_id", "second_score", "margin"]
    with (reports / "kb_self_consistency.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report["rows"])
    with (reports / "kb_similarity_conflicts.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report["competitor_warnings"])
    print(json.dumps({key: value for key, value in report.items() if key not in {"rows", "competitor_warnings"}}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-consistency-only", action="store_true")
    args = parser.parse_args()
    if args.self_consistency_only:
        report = self_consistency_only()
        if report["status"] != "passed":
            raise SystemExit(1)
        return
    from src.evaluation.evaluator import run_development_evaluation
    summary = run_development_evaluation(ROOT)
    print(json.dumps(json_safe(summary), indent=2))


if __name__ == "__main__":
    main()
