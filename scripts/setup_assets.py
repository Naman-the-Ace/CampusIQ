"""Download and verify CampusIQ's external assets during explicit setup only."""
from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NLTK_DIR = ROOT / ".nltk_data"
MODEL_DIR = ROOT / "models" / "all-MiniLM-L6-v2"
REPORT_PATH = ROOT / "reports" / "asset_setup.json"
NLTK_RESOURCES = ("stopwords", "words", "wordnet", "omw-1.4")
REQUIRED_TYPOS = ("admision", "scholership", "hostle", "applly", "placemnt")


def nltk_resource_available(resource: str) -> bool:
    import nltk

    lookups = (f"corpora/{resource}", f"corpora/{resource}.zip")
    for lookup in lookups:
        try:
            nltk.data.find(lookup, paths=[str(NLTK_DIR)])
            return True
        except LookupError:
            continue
    return False


def main() -> None:
    NLTK_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    os.environ["NLTK_DATA"] = str(NLTK_DIR)

    import nltk
    from nltk.corpus import words

    resource_status: dict[str, dict[str, object]] = {}
    for resource in NLTK_RESOURCES:
        cached = nltk_resource_available(resource)
        if not cached:
            downloaded = nltk.download(resource, download_dir=str(NLTK_DIR), quiet=False)
            if not downloaded:
                raise RuntimeError(f"Unable to download NLTK resource: {resource}")
        if not nltk_resource_available(resource):
            raise RuntimeError(f"NLTK resource failed verification: {resource}")
        resource_status[resource] = {"verified": True, "cache_reused": cached}

    model_files = ("config.json", "modules.json", "model.safetensors", "tokenizer.json")
    model_cached = all((MODEL_DIR / name).is_file() for name in model_files)
    if not model_cached:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="sentence-transformers/all-MiniLM-L6-v2",
            local_dir=str(MODEL_DIR),
            allow_patterns=[
                "*.json", "*.txt", "*.safetensors", "1_Pooling/*", "special_tokens_map.json"
            ],
        )
    missing = [name for name in model_files if not (MODEL_DIR / name).is_file()]
    if missing:
        raise RuntimeError(f"Model snapshot is incomplete; missing: {missing}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    model = SentenceTransformer(str(MODEL_DIR), device="cpu", local_files_only=True)
    embedding = model.encode(
        ["CampusIQ verifies local sentence embeddings."],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    if embedding.shape != (384,):
        raise AssertionError(f"Expected embedding shape (384,), got {embedding.shape}")
    if not np.isfinite(embedding).all():
        raise AssertionError("Embedding contains non-finite values")
    norm = float(np.linalg.norm(embedding))
    if not np.isclose(norm, 1.0, atol=1e-5):
        raise AssertionError(f"Embedding is not normalized: norm={norm}")

    dictionary = {word.lower() for word in words.words()}
    typo_status = {typo: {"in_english_words": typo in dictionary} for typo in REQUIRED_TYPOS}
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "passed",
        "python": sys.version,
        "platform": platform.platform(),
        "nltk_data_path": str(NLTK_DIR.relative_to(ROOT)),
        "nltk_resources": resource_status,
        "model": {
            "name": "sentence-transformers/all-MiniLM-L6-v2",
            "local_path": str(MODEL_DIR.relative_to(ROOT)),
            "cache_reused": model_cached,
            "device": "cpu",
            "embedding_dimension": int(embedding.size),
            "embedding_finite": bool(np.isfinite(embedding).all()),
            "embedding_norm": norm,
            "torch_version": torch.__version__,
            "sentence_transformers_version": importlib.metadata.version("sentence-transformers"),
        },
        "required_typo_dictionary_check": typo_status,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Asset setup PASSED; report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
