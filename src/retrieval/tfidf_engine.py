"""Word and character TF-IDF engines with exactly one document per FAQ."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfEngine:
    def __init__(
        self,
        documents: list[str],
        analyzer: str = "word",
        max_features: int = 10000,
    ) -> None:
        if analyzer == "word":
            self.vectorizer = TfidfVectorizer(
                ngram_range=(1, 2), max_features=max_features, sublinear_tf=True,
            )
        elif analyzer == "char":
            self.vectorizer = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5),
                max_features=max_features, sublinear_tf=True,
            )
        else:
            raise ValueError("TF-IDF analyzer must be 'word' or 'char'")
        self.analyzer = analyzer
        self.document_count = len(documents)
        self.document_matrix = self.vectorizer.fit_transform(documents)

    def similarities(self, query: str) -> np.ndarray:
        query_vector = self.vectorizer.transform([query])
        return (self.document_matrix @ query_vector.T).toarray().ravel().astype(np.float32)
