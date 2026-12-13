from __future__ import annotations

from copy import deepcopy

from src.data_validator import CATEGORIES, validate_fact_consistency, validate_knowledge_base


def test_actual_kb_is_valid(kb_records, demo_policy):
    assert validate_knowledge_base(kb_records, demo_policy) == []


def test_minimum_record_count(kb_records):
    errors = validate_knowledge_base(kb_records[:49])
    assert any("at least 50" in error for error in errors)


def test_missing_fields(kb_records):
    del kb_records[0]["answer"]
    assert any("missing fields" in error for error in validate_knowledge_base(kb_records))


def test_duplicate_ids(kb_records):
    kb_records[1]["id"] = kb_records[0]["id"]
    assert any("Duplicate FAQ IDs" in error for error in validate_knowledge_base(kb_records))


def test_invalid_category(kb_records):
    kb_records[0]["category"] = "General"
    errors = validate_knowledge_base(kb_records)
    assert any("invalid category" in error for error in errors)


def test_missing_category_coverage(kb_records):
    records = [record for record in kb_records if record["category"] != "Placements"]
    records.extend(deepcopy(kb_records[:10]))
    errors = validate_knowledge_base(records)
    assert any("Missing required category: Placements" in error for error in errors)


def test_incorrect_id_prefix(kb_records):
    kb_records[0]["id"] = "ACD099"
    assert any("prefix" in error for error in validate_knowledge_base(kb_records))


def test_alternate_question_count(kb_records):
    kb_records[0]["alternate_questions"] = kb_records[0]["alternate_questions"][:1]
    assert any("exactly two" in error for error in validate_knowledge_base(kb_records))


def test_keyword_count_and_uniqueness(kb_records):
    kb_records[0]["keywords"] = ["one", "one", "three", "four"]
    errors = validate_knowledge_base(kb_records)
    assert any("keywords must be unique" in error for error in errors)
    kb_records[0]["keywords"] = ["one", "two", "three"]
    assert any("exactly four" in error for error in validate_knowledge_base(kb_records))


def test_duplicate_canonical_and_alternate_questions(kb_records):
    kb_records[1]["question"] = kb_records[0]["question"]
    kb_records[2]["alternate_questions"][0] = kb_records[0]["alternate_questions"][0]
    errors = validate_knowledge_base(kb_records)
    assert any("duplicate canonical" in error for error in errors)
    assert any("duplicate alternate" in error for error in errors)


def test_invalid_iso_date(kb_records):
    kb_records[0]["updated_at"] = "2026-02-30"
    assert any("valid ISO date" in error for error in validate_knowledge_base(kb_records))


def test_fact_registry_consistency(kb_records, demo_policy):
    assert validate_fact_consistency(kb_records, demo_policy) == []
    kb_records[0]["answer"] = kb_records[0]["answer"].replace("10–20 April 2027", "11–21 April 2027")
    errors = validate_fact_consistency(kb_records, demo_policy)
    assert errors


def test_important_numeric_policies(kb_records, demo_policy):
    attendance = next(record for record in kb_records if record["id"] == "ACD003")
    placement = next(record for record in kb_records if record["id"] == "PLA002")
    assert demo_policy["facts"]["attendance_requirement"]["value"] == 75
    assert "75 percent" in attendance["answer"]
    assert demo_policy["facts"]["placement_minimum_cgpa"]["value"] == 6.5
    assert "CGPA 6.5" in placement["answer"]
    attendance["answer"] = attendance["answer"].replace("75 percent", "70 percent")
    assert validate_fact_consistency(kb_records, demo_policy)


def test_all_categories_have_ten_records(kb_records):
    assert {category: sum(record["category"] == category for record in kb_records) for category in CATEGORIES} == {
        category: 10 for category in CATEGORIES
    }
