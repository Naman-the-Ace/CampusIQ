"""Conservative, dictionary-guarded spelling correction for college queries."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import nltk
from nltk.corpus import stopwords, wordnet as wn, words
from nltk.stem import WordNetLemmatizer
from rapidfuzz import fuzz
from rapidfuzz.distance import DamerauLevenshtein

from src.utils.helpers import PROJECT_ROOT

ALPHA_TOKEN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]+(?![A-Za-z0-9])")
PROTECTED_ACRONYMS = {
    "cgpa", "gpa", "noc", "wifi", "id", "jee", "gate", "ug", "pg",
    "phd", "hod", "erp", "lms", "ctc", "dsa",
}
PROTECTED_OOS = {
    "book", "flight", "flights", "movie", "movies", "booking", "cancelling",
    "music", "weather", "reservation", "hotel", "recommend", "python",
}


@lru_cache(maxsize=4)
def cached_english_words(nltk_path: str) -> frozenset[str]:
    if nltk_path not in nltk.data.path:
        nltk.data.path.insert(0, nltk_path)
    return frozenset(word.casefold() for word in words.words())


def build_domain_vocabulary(records: Iterable[dict]) -> tuple[str, ...]:
    vocabulary: set[str] = set()
    for record in records:
        texts = [record.get("category", ""), record.get("question", "")]
        texts.extend(record.get("alternate_questions", []))
        texts.extend(record.get("keywords", []))
        for text in texts:
            vocabulary.update(token.casefold() for token in re.findall(r"[A-Za-z]+", text) if len(token) >= 4)
    return tuple(sorted(vocabulary))


class TypoCorrector:
    def __init__(
        self,
        records: Iterable[dict],
        nltk_data_path: str | Path | None = None,
        domain_vocabulary: Iterable[str] | None = None,
    ) -> None:
        self.nltk_path = str(Path(nltk_data_path or PROJECT_ROOT / ".nltk_data").resolve())
        if self.nltk_path not in nltk.data.path:
            nltk.data.path.insert(0, self.nltk_path)
        self.domain_vocabulary = tuple(sorted(domain_vocabulary or build_domain_vocabulary(records)))
        self.domain_set = frozenset(self.domain_vocabulary)
        self._english_words = cached_english_words(self.nltk_path)
        self._stopwords = frozenset(stopwords.words("english"))
        self._lemmatizer = WordNetLemmatizer()

    def _is_valid_english(self, token: str) -> bool:
        if token in self._english_words:
            return True
        for pos in (wn.NOUN, wn.VERB, wn.ADJ, wn.ADJ_SAT):
            forms = {self._lemmatizer.lemmatize(token, pos=pos).casefold()}
            morphological = wn.morphy(token, pos=pos)
            if morphological:
                forms.add(morphological.casefold())
            for form in forms:
                if form in self._english_words or wn.synsets(form, pos=pos):
                    return True
        return False

    @staticmethod
    def _maximum_distance(length: int) -> int:
        if 4 <= length <= 6:
            return 1
        if 7 <= length <= 10:
            return 2
        return 3

    def correct_token(self, token: str) -> dict | None:
        lowered = token.casefold()
        if (
            len(lowered) < 4
            or not lowered.isalpha()
            or lowered in self.domain_set
            or lowered in PROTECTED_ACRONYMS
            or lowered in PROTECTED_OOS
            or lowered in self._stopwords
            or self._is_valid_english(lowered)
        ):
            return None

        candidates = []
        maximum_distance = self._maximum_distance(len(lowered))
        for candidate in self.domain_vocabulary:
            if candidate[0] != lowered[0] or abs(len(candidate) - len(lowered)) > 2:
                continue
            distance = int(DamerauLevenshtein.distance(lowered, candidate))
            if distance == 0 or distance > maximum_distance:
                continue
            score = float(fuzz.ratio(lowered, candidate))
            if score < 70.0:  # sanity floor only; edit distance drives acceptance
                continue
            candidates.append((distance, -score, candidate, score))
        if not candidates:
            return None
        candidates.sort()
        best_distance = candidates[0][0]
        best = [item for item in candidates if item[0] == best_distance]
        if len(best) != 1:
            return None
        _, _, corrected, score = best[0]
        return {
            "original": token,
            "corrected": corrected,
            "distance": best_distance,
            "score": round(score, 1),
        }

    def correct_text(self, text: str) -> tuple[str, list[dict]]:
        corrections: list[dict] = []

        def replace(match: re.Match[str]) -> str:
            correction = self.correct_token(match.group(0))
            if correction is None:
                return match.group(0)
            corrections.append(correction)
            return correction["corrected"]

        return ALPHA_TOKEN.sub(replace, text), corrections
