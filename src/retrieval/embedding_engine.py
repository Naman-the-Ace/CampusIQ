"""Local CPU sentence-embedding engine; no runtime model downloads."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from src.utils.helpers import PROJECT_ROOT


class EmbeddingBackend(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        ...


class SentenceEmbeddingEngine:
    def __init__(
        self,
        model_path: str | Path | None = None,
        batch_size: int = 32,
        backend: EmbeddingBackend | None = None,
    ) -> None:
        self.model_path = Path(model_path or PROJECT_ROOT / "models" / "all-MiniLM-L6-v2").resolve()
        self.batch_size = batch_size
        self.backend = backend
        if backend is None:
            if not self.model_path.is_dir():
                raise FileNotFoundError(f"Local embedding model is missing: {self.model_path}")
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
            self.backend = SentenceTransformer(str(self.model_path), device="cpu", local_files_only=True)
            self.model_name = "sentence-transformers/all-MiniLM-L6-v2"
        else:
            self.model_name = "provided-embedding-backend"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        values = list(texts)
        if not values:
            return np.empty((0, 0), dtype=np.float32)
        if hasattr(self.backend, "encode"):
            try:
                embeddings = self.backend.encode(
                    values,
                    batch_size=self.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            except TypeError:
                embeddings = self.backend.encode(values)
        else:
            raise TypeError("Embedding backend does not provide encode()")
        array = np.asarray(embeddings, dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.shape[0] != len(values) or array.shape[1] == 0:
            raise ValueError(f"Invalid embedding shape {array.shape} for {len(values)} texts")
        if not np.isfinite(array).all():
            raise ValueError("Embedding backend returned non-finite values")
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("Cannot normalize a zero embedding")
        return array / norms
