"""Single shared assistant interface for UI, CLI, evaluation, and tests."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config_loader import load_config
from src.decision.confidence_handler import ConfidenceHandler
from src.kb_loader import compute_kb_hash
from src.retrieval.hybrid_retriever import HybridRetriever
from src.utils.helpers import PROJECT_ROOT


class CollegeHelpdeskAssistant:
    def __init__(
        self,
        config: dict[str, Any] | None = None,
        config_path: str | Path | None = None,
        root: Path = PROJECT_ROOT,
        retriever: HybridRetriever | None = None,
        kb_path: Path | None = None,
    ) -> None:
        self.root = Path(root)
        self.config = config or load_config(config_path or self.root / "config" / "settings.yaml")
        self.kb_path = kb_path or self.root / self.config["paths"]["knowledge_base"]
        self.retriever = retriever or HybridRetriever.from_project(self.config, self.root, kb_path=self.kb_path)
        self.confidence_handler = ConfidenceHandler(self.config["confidence"])
        self.kb_hash = compute_kb_hash(self.kb_path)

    def retrieve(
        self,
        query: str,
        mode: str | None = None,
        top_k: int | None = None,
        typo_correction: bool = True,
    ) -> dict[str, Any]:
        selected_mode = mode or self.config["retrieval"].get("default_mode", "hybrid")
        selected_top_k = top_k or self.config["retrieval"].get("top_k", 3)
        return self.retriever.retrieve(
            query, mode=selected_mode, top_k=selected_top_k, typo_correction=typo_correction,
        )

    def ask(
        self,
        query: str,
        mode: str | None = None,
        top_k: int | None = None,
        typo_correction: bool = True,
    ) -> dict[str, Any]:
        retrieval = self.retrieve(query, mode=mode, top_k=top_k, typo_correction=typo_correction)
        decision = self.confidence_handler.decide(retrieval)
        calibrated_mode = self.config["confidence"].get("calibration", {}).get("mode")
        decision.update({
            "mode": retrieval["mode"],
            "results": retrieval["results"],
            "category_scores": retrieval["category_scores"],
            "preprocessing": retrieval["preprocessing"],
            "index_signature": retrieval["index_signature"],
            "knowledge_base_sha256": self.kb_hash,
            "decision_configuration_note": (
                f"Decision thresholds calibrated for {calibrated_mode}."
                if calibrated_mode == retrieval["mode"]
                else "Decision thresholds are not independently calibrated for this diagnostic retrieval mode."
            ),
        })
        return decision

    def category_statistics(self) -> dict[str, int]:
        counts = {category: 0 for category in self.config.get("categories", [])}
        for record in self.retriever.records:
            counts[record["category"]] = counts.get(record["category"], 0) + 1
        return dict(sorted(counts.items()))
