"""Freeze or verify SHA-256 hashes after KB retrieval self-consistency passes."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_datasets import audit_datasets
from src.utils.helpers import read_json, sha256_file

DATA_FILES = ("knowledge_base.json", "dev_queries.csv", "test_queries.csv", "oos_exemplars.json")


def current_hashes(root: Path = ROOT) -> dict[str, str]:
    return {name: sha256_file(root / "data" / name) for name in DATA_FILES}


def verify_dataset_manifest(root: Path = ROOT) -> dict:
    manifest_path = root / "data" / "dataset_manifest.json"
    manifest = read_json(manifest_path)
    actual = current_hashes(root)
    mismatches = {
        name: {"manifest": manifest["sha256"].get(name), "actual": actual[name]}
        for name in DATA_FILES if manifest["sha256"].get(name) != actual[name]
    }
    if mismatches:
        raise RuntimeError(
            "Frozen dataset hash mismatch. Aborting. An explicit documented revision is required: "
            + json.dumps(mismatches)
        )
    return manifest


def freeze_datasets(revise: bool = False, justification: str | None = None, root: Path = ROOT) -> dict:
    audit = audit_datasets(root)
    if audit["status"] != "passed":
        raise RuntimeError("Dataset audit failed; refusing to freeze")
    self_audit_path = root / "reports" / "kb_self_consistency.json"
    self_audit = read_json(self_audit_path)
    if self_audit.get("status") != "passed" or self_audit.get("rank_one_passed") != 180:
        raise RuntimeError("KB self-consistency must pass all 180 formulations before freezing")
    hashes = current_hashes(root)
    manifest_path = root / "data" / "dataset_manifest.json"
    if manifest_path.exists():
        previous = read_json(manifest_path)
        if previous["sha256"] == hashes and not revise:
            print("Existing manifest hashes still match; no revision needed.")
            return previous
        if not revise or not justification or len(justification.strip()) < 10:
            raise RuntimeError("Changing a frozen dataset requires --revise and a substantive --justification")
    manifest = {
        "version": 1,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "hash_algorithm": "SHA-256",
        "sha256": hashes,
        "knowledge_base_self_consistency": {
            "status": self_audit["status"],
            "formulations": self_audit["total_formulations"],
            "rank_one_passed": self_audit["rank_one_passed"],
        },
        "revision": {"was_revision": revise, "justification": justification} if revise else None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revise", action="store_true")
    parser.add_argument("--justification")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        manifest = verify_dataset_manifest(ROOT)
    else:
        manifest = freeze_datasets(revise=args.revise, justification=args.justification)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
