from __future__ import annotations

import json

import pytest

import src.kb_loader as kb_module
from src.kb_loader import (
    add_faq,
    compute_kb_hash,
    get_category_statistics,
    load_knowledge_base,
    next_faq_id,
    save_knowledge_base_atomic,
)


def write_kb(path, records):
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


def test_valid_loading_and_statistics(tmp_path, kb_records):
    path = tmp_path / "knowledge_base.json"
    write_kb(path, kb_records)
    loaded = load_knowledge_base(path)
    assert len(loaded) == 60
    assert set(get_category_statistics(loaded).values()) == {10}


def test_sha256_changes_with_content(tmp_path, kb_records):
    path = tmp_path / "knowledge_base.json"
    write_kb(path, kb_records)
    before = compute_kb_hash(path)
    kb_records[0]["question"] += " Updated"
    write_kb(path, kb_records)
    assert compute_kb_hash(path) != before


def test_atomic_save_and_reload(tmp_path, kb_records, new_faq):
    path = tmp_path / "knowledge_base.json"
    write_kb(path, kb_records)
    original = path.read_bytes()
    save_knowledge_base_atomic(kb_records, path)
    assert load_knowledge_base(path) == kb_records
    assert path.read_bytes() != original  # canonical formatting includes final newline
    added = add_faq(new_faq, path)
    assert added["id"] == "ADM011"
    assert len(load_knowledge_base(path)) == 61
    assert list((tmp_path / "backups").glob("*.json"))


def test_failed_write_preserves_original(tmp_path, kb_records, monkeypatch):
    path = tmp_path / "knowledge_base.json"
    write_kb(path, kb_records)
    original = path.read_bytes()

    def fail_replace(source, destination):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(kb_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        save_knowledge_base_atomic(kb_records, path)
    assert path.read_bytes() == original


def test_invalid_save_preserves_original(tmp_path, kb_records):
    path = tmp_path / "knowledge_base.json"
    write_kb(path, kb_records)
    original = path.read_bytes()
    kb_records[0]["answer"] = ""
    with pytest.raises(ValueError, match="Refusing"):
        save_knowledge_base_atomic(kb_records, path)
    assert path.read_bytes() == original


def test_duplicate_new_faq_rejected(tmp_path, kb_records, new_faq):
    path = tmp_path / "knowledge_base.json"
    write_kb(path, kb_records)
    new_faq["id"] = "ADM001"
    with pytest.raises(ValueError, match="Duplicate FAQ ID"):
        add_faq(new_faq, path)


def test_next_category_specific_id(kb_records):
    assert next_faq_id(kb_records, "Admissions") == "ADM011"
    assert next_faq_id(kb_records, "Campus Facilities") == "FAC011"
