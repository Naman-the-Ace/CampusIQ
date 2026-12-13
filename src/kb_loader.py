"""External JSON knowledge-base loading and safe management operations."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data_validator import CATEGORIES, ID_PREFIXES, validate_knowledge_base
from src.utils.helpers import PROJECT_ROOT, read_json, sha256_file

DEFAULT_KB_PATH = PROJECT_ROOT / "data" / "knowledge_base.json"
DEFAULT_POLICY_PATH = PROJECT_ROOT / "data" / "demo_policy.json"


def compute_kb_hash(path: str | Path = DEFAULT_KB_PATH) -> str:
    return sha256_file(path)


def load_knowledge_base(
    path: str | Path = DEFAULT_KB_PATH,
    policy_path: str | Path | None = None,
    validate: bool = True,
) -> list[dict[str, Any]]:
    kb_path = Path(path)
    records = read_json(kb_path)
    if validate:
        candidate_policy_path = Path(policy_path) if policy_path else kb_path.with_name("demo_policy.json")
        policy = read_json(candidate_policy_path) if candidate_policy_path.exists() else None
        errors = validate_knowledge_base(records, policy=policy)
        if errors:
            raise ValueError("Knowledge-base validation failed:\n- " + "\n- ".join(errors))
    return records


def get_category_statistics(records: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(record["category"] for record in records)
    return {category: counts[category] for category in CATEGORIES}


def next_faq_id(records: list[dict[str, Any]], category: str) -> str:
    if category not in CATEGORIES:
        raise ValueError(f"Unknown category: {category}")
    prefix = ID_PREFIXES[category]
    used = [int(record["id"][3:]) for record in records if re.fullmatch(prefix + r"\d{3}", record.get("id", ""))]
    candidate = max(used, default=0) + 1
    if candidate > 999:
        raise ValueError(f"No IDs remain for {category}")
    return f"{prefix}{candidate:03d}"


def save_knowledge_base_atomic(
    records: list[dict[str, Any]],
    path: str | Path = DEFAULT_KB_PATH,
    policy: dict[str, Any] | None = None,
) -> str:
    errors = validate_knowledge_base(records, policy=policy)
    if errors:
        raise ValueError("Refusing to save invalid knowledge base:\n- " + "\n- ".join(errors))
    kb_path = Path(path)
    kb_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=kb_path.parent,
            prefix=kb_path.name + ".", suffix=".tmp", delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(records, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if kb_path.exists():
            backup_dir = kb_path.parent / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            shutil.copy2(kb_path, backup_dir / f"{kb_path.stem}.{stamp}{kb_path.suffix}")
        os.replace(temporary_name, kb_path)
        temporary_name = None
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)
    return compute_kb_hash(kb_path)


def add_faq(
    record: dict[str, Any],
    path: str | Path = DEFAULT_KB_PATH,
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    kb_path = Path(path)
    records = load_knowledge_base(kb_path, policy_path=policy_path)
    candidate = dict(record)
    if not candidate.get("id"):
        candidate["id"] = next_faq_id(records, candidate.get("category", ""))
    if any(existing["id"] == candidate["id"] for existing in records):
        raise ValueError(f"Duplicate FAQ ID: {candidate['id']}")
    candidate_policy_path = Path(policy_path) if policy_path else kb_path.with_name("demo_policy.json")
    policy = read_json(candidate_policy_path) if candidate_policy_path.exists() else None
    updated = [*records, candidate]
    save_knowledge_base_atomic(updated, kb_path, policy=policy)
    return candidate


def generate_demo_handbook(
    policy_path: str | Path = DEFAULT_POLICY_PATH,
    output_path: str | Path | None = None,
) -> Path:
    source = Path(policy_path)
    policy = read_json(source)
    destination = Path(output_path) if output_path else source.with_suffix(".md")
    lines = [
        f"# {policy['institution']} — Fictional Demo Handbook",
        "",
        "> **Fictional demonstration data only.** " + policy["disclaimer"],
        "",
        "This file is generated from `demo_policy.json`; the JSON registry is the source of truth.",
        "",
        "| Fact key | Value | Unit |",
        "|---|---|---|",
    ]
    for key, fact in policy["facts"].items():
        unit = fact["unit"] if fact["unit"] is not None else "—"
        lines.append(f"| `{key}` | {fact['display']} | {unit} |")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination
