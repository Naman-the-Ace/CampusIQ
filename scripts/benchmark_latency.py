"""Measure real local-model initialization, indexing, retrieval, and decision latency."""
from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.assistant import CollegeHelpdeskAssistant
from src.config_loader import load_config
from src.kb_loader import load_knowledge_base
from src.retrieval.embedding_engine import SentenceEmbeddingEngine
from src.retrieval.hybrid_retriever import HybridRetriever
from src.utils.helpers import json_safe, read_json


def total_ram_bytes() -> int | None:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong), ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong), ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]
        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.total_physical)
    if hasattr(os, "sysconf"):
        try:
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (ValueError, OSError):
            pass
    return None


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["NLTK_DATA"] = str(ROOT / ".nltk_data")
    config = load_config(ROOT / "config" / "settings.yaml")
    model_path = ROOT / config["paths"]["model"]
    started = time.perf_counter()
    engine = SentenceEmbeddingEngine(model_path, batch_size=config["model"]["batch_size"])
    model_initialization_seconds = time.perf_counter() - started

    records = load_knowledge_base(ROOT / config["paths"]["knowledge_base"])
    exemplars = read_json(ROOT / config["paths"]["oos_exemplars"])
    started = time.perf_counter()
    retriever = HybridRetriever(records, exemplars, config, embedding_engine=engine)
    index_construction_seconds = time.perf_counter() - started
    assistant = CollegeHelpdeskAssistant(config=config, root=ROOT, retriever=retriever)

    development = pd.read_csv(ROOT / "data" / "dev_queries.csv")
    demo_ids = ["DEV-D01", "DEV-P02", "DEV-T01", "DEV-A02", "DEV-O01", "DEV-D06"]
    queries = [row["query"] for row in development.to_dict(orient="records") if row["query_id"] in demo_ids]
    warmup = int(config["evaluation"].get("latency_warmup", 5))
    repetitions = int(config["evaluation"].get("latency_repetitions", 30))
    for index in range(warmup):
        assistant.ask(queries[index % len(queries)])

    retrieval_ms = []
    end_to_end_ms = []
    for index in range(repetitions):
        query = queries[index % len(queries)]
        started = time.perf_counter()
        assistant.retrieve(query)
        retrieval_ms.append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        assistant.ask(query)
        end_to_end_ms.append((time.perf_counter() - started) * 1000)

    ram = total_ram_bytes()
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor() or "Not reported by platform.processor()",
            "logical_cpu_count": os.cpu_count(),
            "ram_gib": ram / (1024 ** 3) if ram else None,
            "python": sys.version,
            "model": config["model"]["name"],
            "torch_version": importlib.metadata.version("torch"),
            "sentence_transformers_version": importlib.metadata.version("sentence-transformers"),
            "device": "cpu",
        },
        "dataset": {"faq_count": len(records), "formulation_embeddings": len(retriever.formulations), "oos_exemplars": len(exemplars)},
        "measurement": {
            "method": "time.perf_counter; development/demo queries only; sequential single-process CPU execution",
            "warmup_queries": warmup,
            "repetitions_per_measurement": repetitions,
            "queries": queries,
            "query_dataset": "data/dev_queries.csv",
        },
        "model_initialization_seconds": model_initialization_seconds,
        "knowledge_base_index_construction_seconds": index_construction_seconds,
        "retrieval_latency_ms": {
            "mean": statistics.fmean(retrieval_ms),
            "p95": float(np.percentile(retrieval_ms, 95)),
            "minimum": min(retrieval_ms), "maximum": max(retrieval_ms),
            "samples": retrieval_ms,
        },
        "end_to_end_latency_ms": {
            "mean": statistics.fmean(end_to_end_ms),
            "p95": float(np.percentile(end_to_end_ms, 95)),
            "minimum": min(end_to_end_ms), "maximum": max(end_to_end_ms),
            "samples": end_to_end_ms,
        },
    }
    output = ROOT / "reports" / "latency.json"
    output.write_text(json.dumps(json_safe(report), indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"retrieval_latency_ms", "end_to_end_latency_ms"}}, indent=2))
    print(json.dumps({
        "retrieval_mean_ms": report["retrieval_latency_ms"]["mean"],
        "retrieval_p95_ms": report["retrieval_latency_ms"]["p95"],
        "end_to_end_mean_ms": report["end_to_end_latency_ms"]["mean"],
        "end_to_end_p95_ms": report["end_to_end_latency_ms"]["p95"],
    }, indent=2))


if __name__ == "__main__":
    main()
