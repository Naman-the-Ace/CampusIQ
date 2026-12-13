"""Command-line interface using the shared CollegeHelpdeskAssistant."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.assistant import CollegeHelpdeskAssistant
from src.utils.helpers import PROJECT_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CampusIQ Intelligent College Helpdesk Assistant")
    parser.add_argument("--query", required=True, help="Student query (maximum 300 characters)")
    parser.add_argument("--top-k", type=int, default=3, choices=range(1, 4), metavar="1..3")
    parser.add_argument("--show-scores", action="store_true", help="Show component similarity scores")
    parser.add_argument("--mode", choices=("hybrid", "tfidf", "dense", "char"), default="hybrid")
    parser.add_argument("--no-typo-correction", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("NLTK_DATA", str(PROJECT_ROOT / ".nltk_data"))
    assistant = CollegeHelpdeskAssistant(root=PROJECT_ROOT)
    result = assistant.ask(
        args.query, mode=args.mode, top_k=args.top_k,
        typo_correction=not args.no_typo_correction,
    )
    print("CampusIQ — Intelligent College Helpdesk Assistant")
    print("Fictional demonstration data only; not real institutional information.")
    print(f"Decision Status: {result['status_label']} ({result['action'].upper()})")
    print(f"Similarity Score: {result['top_score']:.4f} (not a probability)")
    if result["corrections"]:
        print("Typo corrections: " + json.dumps(result["corrections"], ensure_ascii=False))
    if result["action"] == "answer":
        primary = result["primary_result"]
        print(f"Category: {primary['category']}")
        print(f"FAQ: {primary['faq_id']} — {primary['question']}")
        print(f"Answer: {primary['answer']}")
    elif result["action"] == "clarify":
        print(result["message"])
        for suggestion in result["suggestions"]:
            print(f"- {suggestion['faq_id']} [{suggestion['category']}] {suggestion['question']}")
    else:
        print(result["message"])
    if args.show_scores:
        print("Top-three score breakdown:")
        for item in result["results"]:
            print(
                f"- {item['faq_id']}: active={item['ranking_score']:.4f}; "
                f"semantic={item['semantic_score']:.4f}; word={item['word_score']:.4f}; "
                f"character={item['character_score']:.4f}; hybrid={item['hybrid_score']:.4f}"
            )
        print("OOS signals: " + json.dumps(result["oos_signal"]))
    print(result["decision_configuration_note"])


if __name__ == "__main__":
    main()
