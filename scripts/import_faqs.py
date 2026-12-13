"""Validate the KB, render its policy handbook, or atomically import FAQ CSV rows."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_validator import CATEGORIES
from src.kb_loader import (
    DEFAULT_KB_PATH,
    DEFAULT_POLICY_PATH,
    generate_demo_handbook,
    get_category_statistics,
    load_knowledge_base,
    next_faq_id,
    save_knowledge_base_atomic,
)
from src.utils.helpers import read_json


def records_from_csv(path: Path, existing: list[dict]) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            category = row["category"]
            if category not in CATEGORIES:
                raise ValueError(f"Invalid import category: {category}")
            records.append({
                "id": row.get("id", "").strip() or next_faq_id([*existing, *records], category),
                "category": category,
                "question": row["question"].strip(),
                "answer": row["answer"].strip(),
                "alternate_questions": [row["alternate_question_1"].strip(), row["alternate_question_2"].strip()],
                "keywords": [row[f"keyword_{index}"].strip() for index in range(1, 5)],
                "source": row["source"].strip() or f"CampusIQ Demo Handbook - {category}",
                "updated_at": row["updated_at"].strip(),
            })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="FAQ CSV to validate and import")
    parser.add_argument("--kb", type=Path, default=DEFAULT_KB_PATH)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY_PATH)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--render-handbook", action="store_true")
    args = parser.parse_args()

    policy = read_json(args.policy)
    records = load_knowledge_base(args.kb, policy_path=args.policy)
    if args.render_handbook:
        print(f"Generated {generate_demo_handbook(args.policy)}")
    if args.input:
        additions = records_from_csv(args.input, records)
        combined = [*records, *additions]
        if args.validate_only:
            from src.data_validator import assert_valid_knowledge_base
            assert_valid_knowledge_base(combined, policy)
            print(f"Validated {len(additions)} imported FAQ(s); no file changed.")
        else:
            digest = save_knowledge_base_atomic(combined, args.kb, policy=policy)
            print(f"Imported {len(additions)} FAQ(s); SHA-256={digest}")
    else:
        print(json.dumps({
            "status": "valid",
            "total_faqs": len(records),
            "categories": get_category_statistics(records),
            "mapped_faqs": len(policy["faq_fact_map"]),
        }, indent=2))


if __name__ == "__main__":
    main()
