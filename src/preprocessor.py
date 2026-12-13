"""Deterministic three-track NLP preprocessing without Punkt or runtime downloads."""
from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from src.typo_corrector import TypoCorrector
from src.utils.helpers import PROJECT_ROOT

SHORTHAND = {
    "hw": "how", "cn": "can", "fr": "for", "pls": "please", "plz": "please",
    "u": "you", "dept": "department", "docs": "documents", "sem": "semester",
    "cert": "certificate", "prof": "professor", "info": "information",
    "exam": "examination", "exams": "examinations",
}
PRESERVED_STOPWORDS = {
    "not", "no", "never", "without", "when", "where", "how", "what", "who", "which",
}
QUESTION_SCAFFOLDING = PRESERVED_STOPWORDS | {
    "is", "are", "am", "was", "were", "be", "been", "being", "do", "does", "did",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "i", "me", "my", "we", "our", "you", "your", "it", "its", "this", "that",
}
DEFAULT_GENERIC_WORDS = {
    "need", "want", "get", "know", "tell", "give", "help", "please",
    "process", "information", "details",
}
TOKEN_PATTERN = re.compile(r"[a-z]+(?:-[a-z]+)?|\d+(?:\.\d+)?")


class QueryPreprocessor:
    def __init__(
        self,
        records: Iterable[dict],
        config: dict[str, Any] | None = None,
        typo_corrector: TypoCorrector | None = None,
        nltk_data_path: str | Path | None = None,
    ) -> None:
        self.records = list(records)
        self.config = config or {}
        preprocessing = self.config.get("preprocessing", {})
        self.max_length = int(preprocessing.get("max_query_length", 300))
        self.lemmatize = bool(preprocessing.get("lemmatize", True))
        self.generic_words = set(preprocessing.get("generic_intent_words", DEFAULT_GENERIC_WORDS))
        self.nltk_path = str(Path(nltk_data_path or PROJECT_ROOT / ".nltk_data").resolve())
        if self.nltk_path not in nltk.data.path:
            nltk.data.path.insert(0, self.nltk_path)
        self.stopwords = set(stopwords.words("english")) - PRESERVED_STOPWORDS
        self.lemmatizer = WordNetLemmatizer()
        self.typo_corrector = typo_corrector or TypoCorrector(self.records, self.nltk_path)

    @staticmethod
    def _record(transformations: list[dict], step: str, before: str, after: str) -> str:
        if before != after:
            transformations.append({"step": step, "before": before, "after": after})
        return after

    def normalize(self, text: str) -> tuple[str, list[dict]]:
        if not isinstance(text, str):
            raise TypeError("Query must be a string")
        if not text.strip():
            raise ValueError("Query cannot be empty or whitespace-only")
        if len(text) > self.max_length:
            raise ValueError(f"Query exceeds the {self.max_length}-character limit")
        transformations: list[dict] = []
        safe = text.encode("utf-8", errors="replace").decode("utf-8")
        value = self._record(transformations, "unicode_nfkc", safe, unicodedata.normalize("NFKC", safe))
        value = self._record(transformations, "html_strip", value, html.unescape(re.sub(r"<[^>]*>", " ", value)))
        value = self._record(transformations, "lowercase", value, value.casefold())
        value = self._record(transformations, "control_characters", value, re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", value))
        value = self._record(
            transformations, "percentage_normalization", value,
            re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", r"\1 percent", value),
        )
        value = value.replace("–", "-").replace("—", "-").replace("’", "'")
        value = self._record(transformations, "punctuation_normalization", value, re.sub(r"[^\w\s.\-/%@:+']", " ", value))
        value = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", value)
        value = re.sub(r"(?<=\d)\s*/\s*(?=\d)", "/", value)
        value = re.sub(r"(?<=\w)\s*-\s*(?=\w)", "-", value)
        value = self._record(
            transformations, "repeated_character_normalization", value,
            re.sub(r"([a-z])\1{2,}", r"\1\1", value),
        )
        value = self._record(transformations, "whitespace_normalization", value, " ".join(value.split()))
        if not value:
            raise ValueError("Query contains no usable text after normalization")
        return value, transformations

    def expand_shorthand(self, text: str, transformations: list[dict]) -> str:
        def replace(match: re.Match[str]) -> str:
            token = match.group(0)
            return SHORTHAND.get(token, token)

        expanded = re.sub(r"(?<![a-z0-9])[a-z]+(?![a-z0-9])", replace, text)
        return self._record(transformations, "shorthand_expansion", text, expanded)

    def word_tokens(self, text: str) -> list[str]:
        output = []
        for token in TOKEN_PATTERN.findall(text):
            if token in self.stopwords:
                continue
            if self.lemmatize and token.isalpha() and token not in PRESERVED_STOPWORDS:
                token = self.lemmatizer.lemmatize(token)
            output.append(token)
        return output

    def intent_content_tokens(self, text: str) -> list[str]:
        tokens = []
        for token in TOKEN_PATTERN.findall(text):
            if (
                token in self.stopwords
                or token in QUESTION_SCAFFOLDING
                or token in self.generic_words
            ):
                continue
            if self.lemmatize and token.isalpha():
                token = self.lemmatizer.lemmatize(token)
            if token not in self.generic_words and token not in QUESTION_SCAFFOLDING:
                tokens.append(token)
        return tokens

    def process(self, query: str, correct_spelling: bool = True) -> dict[str, Any]:
        original = query
        normalized, transformations = self.normalize(query)
        shorthand = self.expand_shorthand(normalized, transformations)
        character_text = shorthand
        if correct_spelling:
            corrected, corrections = self.typo_corrector.correct_text(shorthand)
            if corrections:
                transformations.append({"step": "typo_correction", "before": shorthand, "after": corrected})
        else:
            corrected, corrections = shorthand, []
        words = self.word_tokens(corrected)
        return {
            "original_query": original,
            "normalized_query": normalized,
            "shorthand_normalized_query": shorthand,
            "corrected_query": corrected,
            "dense_text": corrected,
            "word_text": " ".join(words),
            "character_text": character_text,
            "intent_content_tokens": self.intent_content_tokens(corrected),
            "corrections": corrections,
            "transformations": transformations,
        }
