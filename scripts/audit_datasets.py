"""Audit CampusIQ datasets without evaluating or tuning against final queries."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_validator import CATEGORIES
from src.kb_loader import load_knowledge_base
from src.utils.helpers import json_safe, read_json, sha256_file

SCHEMA = [
    "query_id", "query", "query_type", "expected_faq_id", "expected_category",
    "expected_action", "expected_candidate_categories", "difficulty", "notes",
]
EXPECTED_COUNTS = {
    "dev": {"direct": 8, "paraphrase": 8, "typo": 8, "ambiguous": 12, "out_of_scope": 12},
    "test": {"direct": 12, "paraphrase": 12, "typo": 12, "ambiguous": 12, "out_of_scope": 12},
}
OOS_INTENTS = {
    "Travel", "Transactional booking", "Entertainment", "Weather", "Coding help",
    "Shopping", "Finance outside college", "Real estate", "General knowledge", "Personal advice",
}


def normalize_query(text: str) -> str:
    return " ".join(str(text).casefold().split())


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text).casefold()))


def typo_pairs(notes: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for group in re.findall(r"typo:([^;]+)", str(notes)):
        for item in group.split(","):
            if ">" in item:
                source, target = item.strip().split(">", 1)
                pairs.append((source.strip(), target.strip()))
    return pairs


def max_jaccard(query: str, formulations: list[tuple[str, str]]) -> tuple[float, str]:
    query_tokens = tokens(query)
    best = (0.0, "")
    for faq_id, formulation in formulations:
        formulation_tokens = tokens(formulation)
        union = query_tokens | formulation_tokens
        score = len(query_tokens & formulation_tokens) / len(union) if union else 0.0
        if score > best[0]:
            best = (score, faq_id)
    return best


def audit_datasets(root: Path = ROOT) -> dict:
    os.environ["NLTK_DATA"] = str(root / ".nltk_data")
    from nltk.corpus import wordnet as wn, words

    english_words = {word.casefold() for word in words.words()}
    errors: list[str] = []
    warnings: list[str] = []
    overlap_rows: list[dict] = []
    typo_rows: list[dict] = []
    kb = load_knowledge_base(root / "data" / "knowledge_base.json")
    by_id = {record["id"]: record for record in kb}
    formulations = [
        (record["id"], text)
        for record in kb
        for text in [record["question"], *record["alternate_questions"]]
    ]
    kb_alternates = {normalize_query(text): record["id"] for record in kb for text in record["alternate_questions"]}

    frames: dict[str, pd.DataFrame] = {}
    for split in ("dev", "test"):
        path = root / "data" / f"{split}_queries.csv"
        frame = pd.read_csv(path, keep_default_na=False)
        frames[split] = frame
        if list(frame.columns) != SCHEMA:
            errors.append(f"{split}: schema mismatch: {list(frame.columns)}")
            continue
        expected_total = 48 if split == "dev" else 60
        if len(frame) != expected_total:
            errors.append(f"{split}: expected {expected_total} rows, found {len(frame)}")
        counts = Counter(frame["query_type"])
        if dict(counts) != EXPECTED_COUNTS[split]:
            errors.append(f"{split}: query type distribution {dict(counts)} != {EXPECTED_COUNTS[split]}")
        if frame["query_id"].duplicated().any():
            errors.append(f"{split}: duplicate query_id")
        normalized = frame["query"].map(normalize_query)
        if normalized.duplicated().any():
            errors.append(f"{split}: exact duplicate normalized query")

        for row in frame.to_dict(orient="records"):
            query_id = row["query_id"]
            query = row["query"]
            query_type = row["query_type"]
            normalized_query = normalize_query(query)
            if normalized_query in kb_alternates:
                errors.append(f"{query_id}: query copied from KB alternate {kb_alternates[normalized_query]}")
            if query_type in {"direct", "paraphrase", "typo"}:
                expected = by_id.get(row["expected_faq_id"])
                if expected is None:
                    errors.append(f"{query_id}: unknown expected FAQ {row['expected_faq_id']}")
                elif row["expected_category"] != expected["category"]:
                    errors.append(f"{query_id}: expected category does not match expected FAQ")
                if row["expected_action"] != "answer":
                    errors.append(f"{query_id}: answerable row must expect answer")
            elif query_type == "ambiguous":
                candidates = [item for item in row["expected_candidate_categories"].split("|") if item]
                if len(set(candidates)) < 2 or any(item not in CATEGORIES for item in candidates):
                    errors.append(f"{query_id}: ambiguous row needs at least two valid candidate categories")
                if row["expected_action"] != "clarify":
                    errors.append(f"{query_id}: ambiguous row must expect clarify")
            elif query_type == "out_of_scope":
                if row["expected_action"] != "reject" or row["difficulty"] not in {"easy", "hard"}:
                    errors.append(f"{query_id}: invalid OOS action or difficulty")
            if query_type == "typo":
                pairs = typo_pairs(row["notes"])
                if not pairs:
                    errors.append(f"{query_id}: typo row has no typo annotations")
                for source, target in pairs:
                    in_words = source.casefold() in english_words
                    in_wordnet = bool(wn.synsets(source.casefold()))
                    typo_rows.append({
                        "query_id": query_id, "typo": source, "target": target,
                        "in_nltk_words": in_words, "in_wordnet": in_wordnet,
                        "source_present_in_query": source.casefold() in query.casefold(),
                    })
                    if in_words or in_wordnet:
                        errors.append(f"{query_id}: typo {source!r} is recognized by the English dictionary")
                    if source.casefold() not in query.casefold():
                        errors.append(f"{query_id}: annotated typo {source!r} not present in query")
            score, nearest = max_jaccard(query, formulations)
            if score >= 0.70:
                overlap_rows.append({"query_id": query_id, "split": split, "jaccard": score, "nearest_faq_id": nearest})

        oos = frame[frame["query_type"] == "out_of_scope"]
        if Counter(oos["difficulty"]) != Counter({"easy": 6, "hard": 6}):
            errors.append(f"{split}: OOS cohort must contain six easy and six hard rows")
        answerable = frame[frame["query_type"].isin(["direct", "paraphrase", "typo"])]
        category_counts = Counter(answerable["expected_category"])
        if split == "test" and any(category_counts[category] != 6 for category in CATEGORIES):
            errors.append(f"test: answerable category coverage is not even: {dict(category_counts)}")

    dev_queries = set(frames["dev"]["query"].map(normalize_query))
    test_queries = set(frames["test"]["query"].map(normalize_query))
    overlap = sorted(dev_queries & test_queries)
    if overlap:
        errors.append(f"Development/test exact query overlap: {overlap}")

    exemplars = read_json(root / "data" / "oos_exemplars.json")
    if len(exemplars) != 40:
        errors.append(f"Expected 40 OOS exemplars, found {len(exemplars)}")
    ids = [item.get("id") for item in exemplars]
    if len(ids) != len(set(ids)):
        errors.append("OOS exemplar IDs are not unique")
    intent_counts = Counter(item.get("intent") for item in exemplars)
    if set(intent_counts) != OOS_INTENTS or any(intent_counts[intent] != 4 for intent in OOS_INTENTS):
        errors.append(f"OOS intent coverage is invalid: {dict(intent_counts)}")
    evaluation_queries = dev_queries | test_queries
    oos_queries = [normalize_query(item.get("query", "")) for item in exemplars]
    if len(oos_queries) != len(set(oos_queries)):
        errors.append("Duplicate OOS exemplar queries")
    oos_overlap = sorted(set(oos_queries) & evaluation_queries)
    if oos_overlap:
        errors.append(f"OOS exemplars overlap evaluation queries: {oos_overlap}")

    if overlap_rows:
        warnings.append(f"{len(overlap_rows)} query/formulation pairs have token-Jaccard >= 0.70; inspect warnings, do not auto-reject")
    report = {
        "status": "passed" if not errors else "failed",
        "counts": {
            "knowledge_base": len(kb),
            "dev": len(frames["dev"]),
            "test": len(frames["test"]),
            "oos_exemplars": len(exemplars),
        },
        "query_type_counts": {split: dict(Counter(frame["query_type"])) for split, frame in frames.items()},
        "test_answerable_categories": dict(Counter(
            frames["test"][frames["test"]["query_type"].isin(["direct", "paraphrase", "typo"])]["expected_category"]
        )),
        "dev_test_overlap_count": len(overlap),
        "oos_evaluation_overlap_count": len(oos_overlap),
        "typo_checks": typo_rows,
        "overlap_warning_count": len(overlap_rows),
        "warnings": warnings,
        "errors": errors,
        "hashes": {
            name: sha256_file(root / "data" / name)
            for name in ("knowledge_base.json", "dev_queries.csv", "test_queries.csv", "oos_exemplars.json")
        },
    }
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "dataset_audit.json").write_text(json.dumps(json_safe(report), indent=2), encoding="utf-8")
    with (reports / "dataset_overlap_warnings.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["query_id", "split", "jaccard", "nearest_faq_id"])
        writer.writeheader()
        writer.writerows(overlap_rows)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    report = audit_datasets(args.root)
    print(json.dumps({key: value for key, value in report.items() if key != "typo_checks"}, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
