from __future__ import annotations

from copy import deepcopy
from unittest.mock import patch

import pytest

from test_retriever import FakeEmbeddingBackend
from src.assistant import CollegeHelpdeskAssistant
from src.config_loader import load_config
from src.retrieval.embedding_engine import SentenceEmbeddingEngine
from src.retrieval.hybrid_retriever import HybridRetriever


def test_shared_assistant_query_path(kb_records):
    config = deepcopy(load_config())
    config["confidence"]["reject_threshold"] = 0.10
    config["confidence"]["answer_threshold"] = 0.20
    config["confidence"]["oos_guard"]["enabled"] = False
    engine = SentenceEmbeddingEngine(backend=FakeEmbeddingBackend())
    retriever = HybridRetriever(kb_records, [], config, embedding_engine=engine)
    assistant = CollegeHelpdeskAssistant(config=config, retriever=retriever)
    with patch.object(retriever, "retrieve", wraps=retriever.retrieve) as retrieve:
        result = assistant.ask("What is the hostle fee?")
    assert retrieve.call_count == 1
    assert result["action"] == "answer"
    assert result["primary_result"]["faq_id"] == "FAC001"
    assert result["results"][0]["faq_id"] == "FAC001"
    assert result["corrections"][0]["corrected"] == "hostel"
    assert result["decision_configuration_note"]


def test_threshold_change_reuses_supplied_index(kb_records):
    first_config = deepcopy(load_config())
    engine = SentenceEmbeddingEngine(backend=FakeEmbeddingBackend())
    retriever = HybridRetriever(kb_records, [], first_config, embedding_engine=engine)
    first = CollegeHelpdeskAssistant(config=first_config, retriever=retriever)
    second_config = deepcopy(first_config)
    second_config["confidence"]["answer_threshold"] += 0.01
    second = CollegeHelpdeskAssistant(config=second_config, retriever=retriever)
    assert second.retriever is first.retriever
    assert second.confidence_handler.answer_threshold != first.confidence_handler.answer_threshold


def test_assistant_propagates_input_validation(kb_records):
    engine = SentenceEmbeddingEngine(backend=FakeEmbeddingBackend())
    retriever = HybridRetriever(kb_records, [], embedding_engine=engine)
    assistant = CollegeHelpdeskAssistant(retriever=retriever)
    with pytest.raises(ValueError):
        assistant.ask("   ")
