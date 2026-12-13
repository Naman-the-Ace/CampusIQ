"""Knowledge-base schema and structured fictional-fact validation."""
from __future__ import annotations

import re
from collections import Counter
from datetime import date
from typing import Any, Iterable

CATEGORIES = (
    "Admissions",
    "Academics",
    "Placements",
    "Scholarships",
    "Examinations",
    "Campus Facilities",
)
ID_PREFIXES = {
    "Admissions": "ADM",
    "Academics": "ACD",
    "Placements": "PLA",
    "Scholarships": "SCH",
    "Examinations": "EXM",
    "Campus Facilities": "FAC",
}
REQUIRED_FIELDS = {
    "id", "category", "question", "answer", "alternate_questions",
    "keywords", "source", "updated_at",
}
NUMBER_PATTERN = re.compile(r"\d+(?:[,.]\d+)*")


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def validate_fact_consistency(records: list[dict[str, Any]], policy: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    facts = policy.get("facts")
    fact_map = policy.get("faq_fact_map")
    if not isinstance(facts, dict) or not isinstance(fact_map, dict):
        return ["Policy must contain object-valued 'facts' and 'faq_fact_map'"]
    if policy.get("fictional") is not True:
        errors.append("Demo policy must explicitly set fictional=true")
    if not policy.get("disclaimer"):
        errors.append("Demo policy requires a fictional-data disclaimer")

    record_ids = {record.get("id") for record in records}
    for key, definition in facts.items():
        if not isinstance(definition, dict) or not {"value", "unit", "display"}.issubset(definition):
            errors.append(f"Fact {key} must define value, unit, and display")
        elif not str(definition["display"]).strip():
            errors.append(f"Fact {key} has an empty display")
    for faq_id, keys in fact_map.items():
        if faq_id not in record_ids:
            errors.append(f"Fact map references unknown FAQ {faq_id}")
        if not isinstance(keys, list) or not keys:
            errors.append(f"Fact map for {faq_id} must be a non-empty list")
            continue
        for key in keys:
            if key not in facts:
                errors.append(f"Fact map for {faq_id} references unknown fact {key}")

    for record in records:
        faq_id = record.get("id", "<missing>")
        answer = record.get("answer", "")
        if not isinstance(answer, str):
            continue
        mapped_keys = fact_map.get(faq_id, [])
        for key in mapped_keys:
            if key in facts and str(facts[key]["display"]) not in answer:
                errors.append(f"{faq_id} does not contain mapped display for fact {key}")
        if mapped_keys:
            relevant_facts = [facts[key] for key in mapped_keys if key in facts]
        else:
            # Later FAQs may reuse registry facts without requiring a code change.
            relevant_facts = [fact for fact in facts.values() if str(fact["display"]) in answer]
        allowed_numbers = set()
        for fact in relevant_facts:
            allowed_numbers.update(NUMBER_PATTERN.findall(str(fact["display"])))
        answer_numbers = set(NUMBER_PATTERN.findall(answer))
        unregistered = sorted(answer_numbers - allowed_numbers)
        if unregistered:
            errors.append(f"{faq_id} contains unregistered or unmapped numeric values: {unregistered}")
    return errors


def validate_knowledge_base(
    records: list[dict[str, Any]], policy: dict[str, Any] | None = None
) -> list[str]:
    """Return every validation error; an empty list means valid."""
    errors: list[str] = []
    if not isinstance(records, list):
        return ["Knowledge base root must be a JSON list"]
    if len(records) < 50:
        errors.append(f"Knowledge base requires at least 50 records; found {len(records)}")

    ids: list[str] = []
    category_counts: Counter[str] = Counter()
    formulations: dict[str, str] = {}
    canonical_questions: dict[str, str] = {}
    alternate_questions: dict[str, str] = {}

    for index, record in enumerate(records):
        label = record.get("id", f"row {index + 1}") if isinstance(record, dict) else f"row {index + 1}"
        if not isinstance(record, dict):
            errors.append(f"{label}: record must be an object")
            continue
        missing = REQUIRED_FIELDS - record.keys()
        if missing:
            errors.append(f"{label}: missing fields {sorted(missing)}")
            continue
        faq_id = record["id"]
        category = record["category"]
        if not isinstance(faq_id, str) or not re.fullmatch(r"[A-Z]{3}\d{3}", faq_id):
            errors.append(f"{label}: invalid FAQ ID format")
        else:
            ids.append(faq_id)
        if category not in CATEGORIES:
            errors.append(f"{label}: invalid category {category!r}")
        else:
            category_counts[category] += 1
            if isinstance(faq_id, str) and not faq_id.startswith(ID_PREFIXES[category]):
                errors.append(f"{label}: ID prefix does not match {category}")
        for field in ("question", "answer", "source"):
            if not isinstance(record[field], str) or not record[field].strip():
                errors.append(f"{label}: {field} must be a non-empty string")
        updated_at = record["updated_at"]
        if not isinstance(updated_at, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", updated_at):
            errors.append(f"{label}: updated_at must use YYYY-MM-DD")
        else:
            try:
                date.fromisoformat(updated_at)
            except ValueError:
                errors.append(f"{label}: updated_at is not a valid ISO date")

        alternates = record["alternate_questions"]
        if not isinstance(alternates, list) or len(alternates) != 2:
            errors.append(f"{label}: exactly two alternate questions are required")
            alternates = []
        for alternate in alternates:
            if not isinstance(alternate, str) or not alternate.strip():
                errors.append(f"{label}: alternate questions must be non-empty strings")
            elif isinstance(alternate, str):
                key = _normalized(alternate)
                if key in alternate_questions:
                    errors.append(f"{label}: duplicate alternate question with {alternate_questions[key]}")
                alternate_questions[key] = str(faq_id)
        keywords = record["keywords"]
        if not isinstance(keywords, list) or len(keywords) != 4:
            errors.append(f"{label}: exactly four keywords are required")
        elif any(not isinstance(keyword, str) or not keyword.strip() for keyword in keywords):
            errors.append(f"{label}: keywords must be non-empty strings")
        elif len({_normalized(keyword) for keyword in keywords}) != 4:
            errors.append(f"{label}: keywords must be unique")

        question = record["question"]
        if isinstance(question, str) and question.strip():
            key = _normalized(question)
            if key in canonical_questions:
                errors.append(f"{label}: duplicate canonical question with {canonical_questions[key]}")
            canonical_questions[key] = str(faq_id)
            for formulation in [question, *[item for item in alternates if isinstance(item, str)]]:
                normalized = _normalized(formulation)
                if normalized in formulations and formulations[normalized] != str(faq_id):
                    errors.append(f"{label}: formulation collides with {formulations[normalized]}")
                formulations[normalized] = str(faq_id)

    duplicate_ids = sorted(faq_id for faq_id, count in Counter(ids).items() if count > 1)
    if duplicate_ids:
        errors.append(f"Duplicate FAQ IDs: {duplicate_ids}")
    for category in CATEGORIES:
        if category_counts[category] == 0:
            errors.append(f"Missing required category: {category}")
    if policy is not None:
        errors.extend(validate_fact_consistency(records, policy))
    return errors


def assert_valid_knowledge_base(
    records: list[dict[str, Any]], policy: dict[str, Any] | None = None
) -> None:
    errors = validate_knowledge_base(records, policy=policy)
    if errors:
        raise ValueError("Knowledge-base validation failed:\n- " + "\n- ".join(errors))
