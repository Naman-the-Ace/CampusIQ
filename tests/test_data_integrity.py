from __future__ import annotations

from collections import Counter

import pandas as pd
import pytest

from scripts.freeze_datasets import verify_dataset_manifest
from src.data_validator import CATEGORIES
from src.utils.helpers import PROJECT_ROOT, read_json, sha256_file


def test_dataset_sizes_and_type_distributions():
    expected = {
        "dev": (48, {"direct": 8, "paraphrase": 8, "typo": 8, "ambiguous": 12, "out_of_scope": 12}),
        "test": (60, {"direct": 12, "paraphrase": 12, "typo": 12, "ambiguous": 12, "out_of_scope": 12}),
    }
    for split, (total, distribution) in expected.items():
        frame = pd.read_csv(PROJECT_ROOT / "data" / f"{split}_queries.csv")
        assert len(frame) == total
        assert Counter(frame["query_type"]) == Counter(distribution)
        assert not frame["query"].str.casefold().duplicated().any()


def test_frozen_test_and_kb_hashes():
    manifest = verify_dataset_manifest(PROJECT_ROOT)
    assert manifest["sha256"]["test_queries.csv"] == sha256_file(PROJECT_ROOT / "data" / "test_queries.csv")
    assert manifest["sha256"]["knowledge_base.json"] == sha256_file(PROJECT_ROOT / "data" / "knowledge_base.json")


def test_answerable_test_category_coverage():
    frame = pd.read_csv(PROJECT_ROOT / "data" / "test_queries.csv")
    answerable = frame[frame["query_type"].isin(["direct", "paraphrase", "typo"])]
    assert Counter(answerable["expected_category"]) == Counter({category: 6 for category in CATEGORIES})


def test_dev_test_and_oos_disjointness():
    dev = set(pd.read_csv(PROJECT_ROOT / "data" / "dev_queries.csv")["query"].str.casefold())
    test = set(pd.read_csv(PROJECT_ROOT / "data" / "test_queries.csv")["query"].str.casefold())
    exemplars = {item["query"].casefold() for item in read_json(PROJECT_ROOT / "data" / "oos_exemplars.json")}
    assert not dev & test
    assert not exemplars & (dev | test)


def test_typo_dictionary_validation_evidence():
    audit = read_json(PROJECT_ROOT / "reports" / "dataset_audit.json")
    assert audit["status"] == "passed"
    assert audit["typo_checks"]
    assert all(not item["in_nltk_words"] and not item["in_wordnet"] for item in audit["typo_checks"])


def test_self_retrieval_rank_one_audit_evidence():
    audit = read_json(PROJECT_ROOT / "reports" / "kb_self_consistency.json")
    assert audit["status"] == "passed"
    assert audit["total_formulations"] == 180
    assert audit["rank_one_passed"] == 180
    assert audit["rank_one_failed"] == 0


def test_fictional_contacts_use_nonfunctional_values():
    policy = read_json(PROJECT_ROOT / "data" / "demo_policy.json")
    assert policy["fictional"] is True
    for fact in policy["facts"].values():
        value = str(fact["value"])
        if "@" in value:
            assert value.endswith(".example")
        if value.startswith("+91"):
            assert "00000" in value


def test_no_kb_answers_embedded_in_application_source():
    records = read_json(PROJECT_ROOT / "data" / "knowledge_base.json")
    source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8") + (PROJECT_ROOT / "src" / "cli.py").read_text(encoding="utf-8")
    assert all(record["answer"] not in source for record in records)
    assert all(record["question"] not in source for record in records)
