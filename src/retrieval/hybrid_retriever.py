"""Shared dense, lexical, character, and hybrid FAQ retrieval."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from src.preprocessor import QueryPreprocessor
from src.retrieval.embedding_engine import SentenceEmbeddingEngine
from src.retrieval.tfidf_engine import TfidfEngine
from src.utils.helpers import PROJECT_ROOT, read_json

VALID_MODES = {"tfidf", "dense", "hybrid", "char"}


class HybridRetriever:
    def __init__(
        self,
        records: list[dict[str, Any]],
        oos_exemplars: list[dict[str, str]],
        config: dict[str, Any] | None = None,
        embedding_engine: Any | None = None,
        preprocessor: QueryPreprocessor | None = None,
    ) -> None:
        if not records:
            raise ValueError("At least one FAQ is required")
        self.records = records
        self.oos_exemplars = oos_exemplars
        self.config = config or {}
        self.preprocessor = preprocessor or QueryPreprocessor(records, self.config)
        retrieval = self.config.get("retrieval", {})
        model = self.config.get("model", {})
        self.weights = {
            "semantic": float(retrieval.get("semantic_weight", 0.75)),
            "word": float(retrieval.get("word_weight", 0.15)),
            "character": float(retrieval.get("character_weight", 0.10)),
        }
        if abs(sum(self.weights.values()) - 1.0) > 1e-9:
            raise ValueError("Hybrid weights must sum to 1")
        self.embedding_engine = embedding_engine or SentenceEmbeddingEngine(
            model.get("path", PROJECT_ROOT / "models" / "all-MiniLM-L6-v2"),
            batch_size=int(model.get("batch_size", 32)),
        )
        canonical_json = json.dumps(records, ensure_ascii=False, sort_keys=True).encode("utf-8")
        self.index_signature = hashlib.sha256(canonical_json).hexdigest()

        self.formulations: list[dict[str, str]] = []
        word_documents: list[str] = []
        character_documents: list[str] = []
        for record in records:
            raw_formulations = [record["question"], *record["alternate_questions"]]
            for formulation in raw_formulations:
                processed = self.preprocessor.process(formulation)
                self.formulations.append({
                    "faq_id": record["id"], "text": formulation,
                    "dense_text": processed["dense_text"],
                })
            combined = " ".join([*raw_formulations, *record["keywords"]])
            processed_document = self.preprocessor.process(combined)
            word_documents.append(processed_document["word_text"])
            character_documents.append(processed_document["character_text"])
        self.formulation_faq_ids = [item["faq_id"] for item in self.formulations]
        self.formulation_embeddings = self.embedding_engine.encode(
            [item["dense_text"] for item in self.formulations]
        )
        self.oos_embeddings = (
            self.embedding_engine.encode([item["query"] for item in oos_exemplars])
            if oos_exemplars else np.empty((0, self.formulation_embeddings.shape[1]), dtype=np.float32)
        )
        self.word_engine = TfidfEngine(
            word_documents, analyzer="word", max_features=int(retrieval.get("word_max_features", 10000)),
        )
        self.character_engine = TfidfEngine(
            character_documents, analyzer="char", max_features=int(retrieval.get("character_max_features", 10000)),
        )
        self.word_document_count = self.word_engine.document_count
        self.character_document_count = self.character_engine.document_count

    @classmethod
    def from_project(
        cls,
        config: dict[str, Any],
        root: Path = PROJECT_ROOT,
        embedding_engine: Any | None = None,
        kb_path: Path | None = None,
    ) -> "HybridRetriever":
        from src.kb_loader import load_knowledge_base

        records = load_knowledge_base(kb_path or root / config["paths"]["knowledge_base"])
        exemplars = read_json(root / config["paths"]["oos_exemplars"])
        model_path = root / config["paths"]["model"]
        configured = dict(config)
        configured["model"] = dict(config.get("model", {}))
        configured["model"]["path"] = model_path
        engine = embedding_engine or SentenceEmbeddingEngine(
            model_path, batch_size=int(config.get("model", {}).get("batch_size", 32)),
        )
        return cls(records, exemplars, configured, embedding_engine=engine)

    def _max_pool_dense(self, formulation_scores: np.ndarray) -> np.ndarray:
        output = np.full(len(self.records), -1.0, dtype=np.float32)
        for index, record in enumerate(self.records):
            indices = [i for i, faq_id in enumerate(self.formulation_faq_ids) if faq_id == record["id"]]
            output[index] = float(np.max(formulation_scores[indices]))
        return output

    def component_scores(self, query: str, typo_correction: bool = True) -> dict[str, Any]:
        processed = self.preprocessor.process(query, correct_spelling=typo_correction)
        query_embedding = self.embedding_engine.encode([processed["dense_text"]])[0]
        formulation_scores = self.formulation_embeddings @ query_embedding
        semantic = self._max_pool_dense(formulation_scores)
        word = self.word_engine.similarities(processed["word_text"])
        character = self.character_engine.similarities(processed["character_text"])
        hybrid = (
            self.weights["semantic"] * np.maximum(0.0, semantic)
            + self.weights["word"] * word
            + self.weights["character"] * character
        )
        oos_scores = self.oos_embeddings @ query_embedding if len(self.oos_embeddings) else np.array([])
        best_oos_index = int(np.argmax(oos_scores)) if len(oos_scores) else -1
        return {
            "semantic": semantic,
            "word": word,
            "character": character,
            "hybrid": hybrid.astype(np.float32),
            "preprocessing": processed,
            "best_oos_exemplar_cosine": float(oos_scores[best_oos_index]) if best_oos_index >= 0 else None,
            "best_oos_exemplar_id": self.oos_exemplars[best_oos_index]["id"] if best_oos_index >= 0 else None,
            "best_faq_dense_cosine": float(np.max(semantic)),
        }

    def rank(
        self,
        components: dict[str, Any],
        mode: str = "hybrid",
        top_k: int = 3,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown retrieval mode {mode!r}; choose from {sorted(VALID_MODES)}")
        if top_k < 1:
            raise ValueError("top_k must be at least one")
        score_key = {"tfidf": "word", "dense": "semantic", "hybrid": "hybrid", "char": "character"}[mode]
        ranking_scores = components[score_key]
        indices = sorted(
            range(len(self.records)),
            key=lambda index: (-float(ranking_scores[index]), self.records[index]["id"]),
        )
        selected = indices[:min(top_k, len(indices))]
        results = []
        for index in selected:
            record = self.records[index]
            results.append({
                "faq_id": record["id"],
                "category": record["category"],
                "question": record["question"],
                "answer": record["answer"],
                "semantic_score": float(components["semantic"][index]),
                "word_score": float(components["word"][index]),
                "character_score": float(components["character"][index]),
                "hybrid_score": float(components["hybrid"][index]),
                "ranking_score": float(ranking_scores[index]),
                "ranking_score_name": score_key,
            })
        category_scores: dict[str, float] = {}
        for index, record in enumerate(self.records):
            category = record["category"]
            category_scores[category] = max(category_scores.get(category, -1.0), float(ranking_scores[index]))
        return results, category_scores

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 3,
        typo_correction: bool = True,
    ) -> dict[str, Any]:
        components = self.component_scores(query, typo_correction=typo_correction)
        results, category_scores = self.rank(components, mode=mode, top_k=top_k)
        all_results, _ = self.rank(components, mode=mode, top_k=len(self.records))
        category_best_results: dict[str, dict[str, Any]] = {}
        for result in all_results:
            category_best_results.setdefault(result["category"], result)
        return {
            "query": query,
            "mode": mode,
            "results": results,
            "category_scores": category_scores,
            "category_best_results": category_best_results,
            "best_oos_exemplar_cosine": components["best_oos_exemplar_cosine"],
            "best_oos_exemplar_id": components["best_oos_exemplar_id"],
            "best_faq_dense_cosine": components["best_faq_dense_cosine"],
            "preprocessing": components["preprocessing"],
            "index_signature": self.index_signature,
        }

    def self_consistency_audit(self) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        for formulation in self.formulations:
            response = self.retrieve(formulation["text"], mode="hybrid", top_k=3)
            results = response["results"]
            predicted = results[0]["faq_id"]
            second = results[1] if len(results) > 1 else None
            margin = results[0]["hybrid_score"] - second["hybrid_score"] if second else None
            row = {
                "faq_id": formulation["faq_id"],
                "formulation": formulation["text"],
                "predicted_faq_id": predicted,
                "rank_one": predicted == formulation["faq_id"],
                "top_score": results[0]["hybrid_score"],
                "second_faq_id": second["faq_id"] if second else None,
                "second_score": second["hybrid_score"] if second else None,
                "margin": margin,
            }
            rows.append(row)
            if second and (second["hybrid_score"] >= 0.80 or (margin is not None and margin < 0.05)):
                conflicts.append(row)
        passed = sum(row["rank_one"] for row in rows)
        return {
            "status": "passed" if passed == len(rows) else "failed",
            "total_formulations": len(rows),
            "rank_one_passed": passed,
            "rank_one_failed": len(rows) - passed,
            "high_similarity_competitor_count": len(conflicts),
            "rows": rows,
            "competitor_warnings": conflicts,
        }
