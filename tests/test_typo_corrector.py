from __future__ import annotations

import pytest

from src.typo_corrector import TypoCorrector, build_domain_vocabulary


@pytest.fixture()
def corrector(kb_records):
    return TypoCorrector(kb_records)


@pytest.mark.parametrize("source,target", [
    ("admision", "admission"),
    ("scholership", "scholarship"),
    ("hostle", "hostel"),
    ("applly", "apply"),
    ("placemnt", "placement"),
])
def test_required_typo_corrections(corrector, source, target):
    correction = corrector.correct_token(source)
    assert correction is not None
    assert correction["original"] == source
    assert correction["corrected"] == target
    assert correction["distance"] >= 1
    assert 0 < correction["score"] <= 100


def test_transposition_uses_damerau_levenshtein(corrector):
    correction = corrector.correct_token("hostle")
    assert correction == {"original": "hostle", "corrected": "hostel", "distance": 1, "score": 83.3}


@pytest.mark.parametrize("word", [
    "book", "flight", "flights", "movies", "booking", "cancelling", "music",
    "weather", "reservation", "hotel", "recommend", "python",
])
def test_english_and_oos_vocabulary_protection(corrector, word):
    assert corrector.correct_token(word) is None


@pytest.mark.parametrize("word", ["CGPA", "GPA", "NOC", "Wi-Fi", "ID", "JEE", "GATE", "UG", "PG", "PhD", "HOD", "ERP", "LMS", "CTC", "DSA"])
def test_acronyms_preserved(corrector, word):
    corrected, changes = corrector.correct_text(word)
    assert corrected == word
    assert changes == []


def test_inflected_english_forms_preserved(corrector):
    assert corrector.correct_token("running") is None
    assert corrector.correct_token("flies") is None


def test_ambiguous_candidates_preserve_original(kb_records):
    corrector = TypoCorrector(kb_records, domain_vocabulary=["mail", "main"])
    assert corrector.correct_token("maix") is None


def test_deterministic_correction(corrector):
    assert corrector.correct_text("admision hostle") == corrector.correct_text("admision hostle")


def test_numbers_and_mixed_alphanumeric_skipped(corrector):
    text = "CGPA8.5 admision 1234 abcd123"
    corrected, changes = corrector.correct_text(text)
    assert "1234" in corrected
    assert "abcd123" in corrected
    assert "admission" in corrected


def test_vocabulary_is_sorted_unique_and_kb_derived(kb_records):
    vocabulary = build_domain_vocabulary(kb_records)
    assert list(vocabulary) == sorted(set(vocabulary))
    assert {"admission", "scholarship", "hostel", "apply", "placement"}.issubset(vocabulary)
