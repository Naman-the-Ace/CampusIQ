from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest

from src.retrieval.embedding_engine import SentenceEmbeddingEngine
from src.retrieval.hybrid_retriever import HybridRetriever


class FakeEmbeddingBackend:
    """Deterministic hashed token embeddings; no external model required."""

    def encode(self, texts):
        rows = []
        synonyms = {
            "stay": "hostel", "housing": "hostel", "residence": "hostel",
            "accommodation": "hostel", "repair": "maintenance",
            "charges": "fee", "cost": "fee", "costs": "fee", "price": "fee",
        }
        ignored = {"what", "is", "the", "how", "do", "does", "i", "a", "an", "and", "for", "of", "to", "in", "can", "could", "my", "me", "where", "when", "are"}
        for text in texts:
            vector = np.zeros(128, dtype=np.float32)
            for token in re.findall(r"[a-z0-9]+", text.casefold()):
                token = synonyms.get(token, token)
                if token in ignored:
                    continue
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                vector[int.from_bytes(digest[:2], "little") % len(vector)] += 1.0
            if not vector.any():
                vector[0] = 1.0
            rows.append(vector)
        return np.asarray(rows)


@pytest.fixture()
def retriever(kb_records):
    engine = SentenceEmbeddingEngine(backend=FakeEmbeddingBackend())
    exemplars = [{"id": "OOS-X", "intent": "Weather", "query": "weather forecast tomorrow"}]
    return HybridRetriever(kb_records, exemplars, embedding_engine=engine)


def test_exact_query(retriever):
    response = retriever.retrieve("How do I apply for hostel accommodation?")
    assert response["results"][0]["faq_id"] == "FAC001"


def test_paraphrase_with_fake_embeddings(retriever):
    response = retriever.retrieve("Where can I stay in campus housing?")
    assert response["results"][0]["faq_id"] == "FAC001"


def test_typo_query(retriever):
    response = retriever.retrieve("What is the hostle fee?")
    assert response["results"][0]["faq_id"] == "FAC001"
    assert response["preprocessing"]["corrections"][0]["corrected"] == "hostel"


def test_dense_formulation_index_and_max_pooling(retriever):
    assert retriever.formulation_embeddings.shape == (180, 128)
    components = retriever.component_scores("hostel accommodation")
    response = retriever.retrieve("hostel accommodation")
    for result in response["results"]:
        indices = [i for i, faq_id in enumerate(retriever.formulation_faq_ids) if faq_id == result["faq_id"]]
        query_embedding = retriever.embedding_engine.encode([response["preprocessing"]["dense_text"]])[0]
        expected = max(float((retriever.formulation_embeddings[i] @ query_embedding)) for i in indices)
        assert result["semantic_score"] == pytest.approx(expected)
    assert len(components["semantic"]) == 60


def test_one_lexical_document_per_faq(retriever):
    assert retriever.word_document_count == 60
    assert retriever.character_document_count == 60
    assert retriever.word_engine.document_matrix.shape[0] == 60


def test_no_duplicate_faq_results_and_top_three(retriever):
    results = retriever.retrieve("hostel accommodation", top_k=3)["results"]
    assert len(results) == 3
    assert len({result["faq_id"] for result in results}) == 3
    scores = [result["ranking_score"] for result in results]
    assert scores == sorted(scores, reverse=True)


def test_deterministic_tie_breaking(retriever):
    zeros = np.zeros(60, dtype=np.float32)
    components = {"semantic": zeros, "word": zeros, "character": zeros, "hybrid": zeros}
    first, _ = retriever.rank(components, mode="hybrid", top_k=3)
    second, _ = retriever.rank(components, mode="hybrid", top_k=3)
    assert [item["faq_id"] for item in first] == ["ACD001", "ACD002", "ACD003"]
    assert first == second


def test_top_three_ordering_with_synthetic_scores(retriever):
    semantic = np.zeros(60, dtype=np.float32)
    semantic[0], semantic[1], semantic[2] = 0.2, 0.9, 0.5
    components = {"semantic": semantic, "word": semantic, "character": semantic, "hybrid": semantic}
    results, _ = retriever.rank(components, mode="dense", top_k=3)
    assert [item["faq_id"] for item in results] == ["ADM002", "ADM003", "ADM001"]


def test_score_components_and_modes(retriever):
    for mode, score_name in (("tfidf", "word"), ("dense", "semantic"), ("hybrid", "hybrid"), ("char", "character")):
        result = retriever.retrieve("library hours", mode=mode)["results"][0]
        assert result["ranking_score_name"] == score_name
        for key in ("semantic_score", "word_score", "character_score", "hybrid_score", "ranking_score"):
            assert key in result


def test_oos_exemplar_scoring(retriever):
    response = retriever.retrieve("weather tomorrow")
    assert response["best_oos_exemplar_id"] == "OOS-X"
    assert -1.0 <= response["best_oos_exemplar_cosine"] <= 1.0
    assert -1.0 <= response["best_faq_dense_cosine"] <= 1.0


def test_invalid_mode_and_top_k(retriever):
    with pytest.raises(ValueError, match="Unknown retrieval mode"):
        retriever.retrieve("library", mode="unknown")
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("library", top_k=0)
