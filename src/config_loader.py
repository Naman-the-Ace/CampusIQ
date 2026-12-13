"""YAML configuration loading with project-relative path resolution."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from src.utils.helpers import PROJECT_ROOT, resolve_project_path

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    weights = [config["retrieval"][key] for key in ("semantic_weight", "word_weight", "character_weight")]
    if abs(sum(weights) - 1.0) > 1e-9:
        raise ValueError("Hybrid retrieval weights must sum to 1.0")
    confidence = config["confidence"]
    reject = float(confidence["reject_threshold"])
    answer = float(confidence["answer_threshold"])
    if not 0.0 <= reject < answer:
        raise ValueError("Confidence thresholds must satisfy 0 <= reject < answer")
    if confidence["minimum_score_margin"] < 0:
        raise ValueError("Minimum score margin cannot be negative")


def resolved_path(config: dict[str, Any], key: str, root: Path | None = None) -> Path:
    return resolve_project_path(config["paths"][key], root=root)


def config_copy(config: dict[str, Any]) -> dict[str, Any]:
    return deepcopy(config)
