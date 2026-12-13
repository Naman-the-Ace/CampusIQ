"""Tests for deterministic query normalization and track generation."""
from __future__ import annotations

import pytest

from src.preprocessor import QueryPreprocessor


@pytest.fixture()
def preprocessor(kb_records):
    return QueryPreprocessor(kb_records)


def test_unicode_whitespace_and_html(preprocessor):
    result = preprocessor.process("  <b>ＣＧＰＡ</b>\n   information  ")
    assert result["normalized_query"] == "cgpa information"
    assert "<b>" not in result["dense_text"]


def test_percentage_normalization(preprocessor):
    outputs = [preprocessor.process(value)["normalized_query"] for value in ("75%", "75 %", "75 percent")]
    assert outputs == ["75 percent"] * 3


def test_decimal_preservation(preprocessor):
    result = preprocessor.process("CGPA 8.5 / 10")
    assert "8.5/10" in result["dense_text"]


def test_shorthand_exact_whole_token_replacement(preprocessor):
    result = preprocessor.process("hw cn u plz send docs fr sem exams from dept")
    assert result["shorthand_normalized_query"] == "how can you please send documents for semester examinations from department"
    assert "from" in result["dense_text"]
    assert "form" not in result["dense_text"]


def test_stopword_removal_and_negation_preservation(preprocessor):
    result = preprocessor.process("What is not allowed and where is it?")
    assert "not" in result["word_text"].split()
    assert "what" in result["word_text"].split()
    assert "where" in result["word_text"].split()
    assert "is" not in result["word_text"].split()
    assert "and" not in result["word_text"].split()


def test_intent_content_tokens_remove_small_generic_list(preprocessor):
    result = preprocessor.process("please give information about the fee")
    assert result["intent_content_tokens"] == ["fee"]


def test_three_tracks_keep_character_spelling(preprocessor):
    result = preprocessor.process("What is the hostle fee?")
    assert "hostle" in result["character_text"]
    assert "hostel" in result["dense_text"]
    assert result["corrections"][0]["corrected"] == "hostel"


def test_no_typo_correction_option(preprocessor):
    result = preprocessor.process("hostle", correct_spelling=False)
    assert result["dense_text"] == "hostle"
    assert result["corrections"] == []


@pytest.mark.parametrize("value", ["", "   ", None, 42, ["query"]])
def test_invalid_or_empty_input(preprocessor, value):
    with pytest.raises((TypeError, ValueError)):
        preprocessor.process(value)


def test_query_length_limit(preprocessor):
    with pytest.raises(ValueError, match="300"):
        preprocessor.process("a" * 301)


def test_transformation_history_and_original_preserved(preprocessor):
    raw = "  PLZ show docs  "
    result = preprocessor.process(raw)
    assert result["original_query"] == raw
    assert any(item["step"] == "shorthand_expansion" for item in result["transformations"])
