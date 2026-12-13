"""Allowlist-based, security-scanned packaging for the CampusIQ submission ZIP.

Usage (project-local Python 3.12):
    .\\.venv\\Scripts\\python.exe scripts\\package_submission.py            # scan + build + verify
    .\\.venv\\Scripts\\python.exe scripts\\package_submission.py --verify-only

Never packages .venv, models, .nltk_data, caches, logs, secrets, or the archive itself.
Writes reports/package_audit.json, campusiq_submission.zip, campusiq_submission.zip.sha256.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "campusiq_submission.zip"
CHECKSUM = ROOT / "campusiq_submission.zip.sha256"
AUDIT = ROOT / "reports" / "package_audit.json"
MANIFEST_NAME = "submission_manifest.json"
FIXED_TIMESTAMP = (2026, 12, 10, 12, 0, 0)  # deterministic ZIP metadata

ROOT_FILES = [
    "README.md", "requirements.txt", "requirements-dev.txt", ".gitignore", "pytest.ini",
    "app.py",
]
DIRS = ["src", "config", "scripts", "tests"]
DATA_FILES = [
    "data/knowledge_base.json", "data/demo_policy.json", "data/demo_policy.md",
    "data/dev_queries.csv", "data/test_queries.csv", "data/oos_exemplars.json",
    "data/dataset_manifest.json", "data/faq_import_template.csv",
]
REPORT_FILES = [
    "reports/technical_report.md", "reports/technical_report.pdf",
    "reports/demo_script.md", "reports/interview_notes.md", "reports/rubric_checklist.md",
    "reports/results_summary.json", "reports/evaluation_results.csv", "reports/error_analysis.csv",
    "reports/evaluation_config.json", "reports/calibration_summary.json",
    "reports/calibration_results.csv", "reports/latency.json", "reports/dataset_audit.json",
    "reports/dataset_overlap_warnings.csv", "reports/pytest_results.xml",
    "reports/test_results.json", "reports/report_build.json", "reports/asset_setup.json",
    "reports/installed_versions.txt", "reports/kb_self_consistency.json",
    "reports/kb_self_consistency.csv", "reports/kb_similarity_conflicts.csv",
    "reports/dev_results_summary.json", "reports/dev_evaluation_results.csv",
    "reports/dev_predictions.json", "reports/final_predictions.json",
    "reports/calibrated_config.json",
]
REPORT_GLOBS = [
    "reports/figures/*.png",
    "reports/screenshots/*.png",
    "reports/screenshots/capture_manifest.json",
    "reports/screenshots/README.txt",
]

EXCLUDED_DIRS = {
    ".venv": "local virtual environment", "models": "downloaded model weights (installed by setup_assets.py)",
    ".nltk_data": "downloaded NLTK corpora (installed by setup_assets.py)", ".git": "version-control metadata",
    "__pycache__": "bytecode cache", ".pytest_cache": "pytest cache", ".mypy_cache": "mypy cache",
    ".ruff_cache": "ruff cache", ".streamlit": "streamlit runtime state",
}
EXCLUDED_EXTENSIONS = {".pyc", ".pyo", ".log", ".tmp", ".env", ".pem", ".key", ".zip"}
EXCLUDED_FILES = {
    "DECISIONS.md": "contains a machine-specific absolute path (D002); decisions are summarized in reports/rubric_checklist.md",
    "PROGRESS.md": "internal execution log, not a submission deliverable",
    "reports/technical_report.html": "temporary PDF intermediate",
    "reports/technical_report.css": "temporary PDF intermediate",
    "reports/screenshots/streamlit_server_8765.log": "debug log",
    "reports/screenshots/streamlit_server_8766.log": "debug log",
    "campusiq_submission.zip": "the archive itself",
    "campusiq_submission.zip.sha256": "external checksum of the archive",
}

MANDATORY = [
    "README.md", "requirements.txt", "requirements-dev.txt", "app.py", "pytest.ini",
    "src/assistant.py", "src/cli.py", "src/preprocessor.py", "src/typo_corrector.py",
    "src/kb_loader.py", "src/data_validator.py", "src/config_loader.py",
    "src/decision/confidence_handler.py", "src/retrieval/hybrid_retriever.py",
    "src/retrieval/embedding_engine.py", "src/retrieval/tfidf_engine.py",
    "config/settings.yaml", "scripts/setup_assets.py", "scripts/package_submission.py",
    "scripts/build_report.py", "scripts/report_sections.py", "tests/conftest.py",
    "data/knowledge_base.json", "data/demo_policy.json", "data/dev_queries.csv",
    "data/test_queries.csv", "data/oos_exemplars.json", "data/dataset_manifest.json",
    "reports/technical_report.md", "reports/technical_report.pdf",
    "reports/demo_script.md", "reports/interview_notes.md", "reports/rubric_checklist.md",
    "reports/results_summary.json", "reports/evaluation_results.csv", "reports/error_analysis.csv",
    "reports/test_results.json", "reports/report_build.json", "reports/latency.json",
    "reports/pytest_results.xml", "reports/screenshots/capture_manifest.json",
    "reports/screenshots/01_main_interface.png", "reports/figures/model_comparison.png",
]

SECRET_RULES = [
    ("private_key_header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "critical"),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "critical"),
    ("github_token", re.compile(r"\b(ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,})\b"), "critical"),
    ("openai_style_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"), "critical"),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "critical"),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"), "critical"),
    ("bearer_credential", re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{16,}"), "critical"),
    ("generic_credential_assignment", re.compile(
        r"(?i)(password|passwd|api[_-]?key|secret|access[_-]?token)\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']"), "critical"),
    ("credential_file_name", re.compile(r"(?i)(^|[/\\])(\.env(\..*)?|credentials?|secrets?\.(json|ya?ml|txt))$"), "critical"),
    ("machine_absolute_path", re.compile(r"(C:\\Users\\[A-Za-z]|C:/Users/[A-Za-z]|/home/[a-z]|/Users/[A-Za-z])"), "warning"),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_files() -> list[Path]:
    selected: list[Path] = []
    for name in ROOT_FILES:
        selected.append(ROOT / name)
    for directory in DIRS:
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file():
                selected.append(path)
    for name in DATA_FILES + REPORT_FILES:
        selected.append(ROOT / name)
    for pattern in REPORT_GLOBS:
        selected.extend(sorted(ROOT.glob(pattern)))
    seen: set[Path] = set()
    files: list[Path] = []
    for path in selected:
        rel = path.relative_to(ROOT).as_posix()
        if rel in EXCLUDED_FILES or rel == MANIFEST_NAME:
            continue
        if any(part in EXCLUDED_DIRS for part in path.relative_to(ROOT).parts):
            continue
        if path.suffix.lower() in EXCLUDED_EXTENSIONS:
            continue
        if path.resolve() in seen:
            continue
        seen.add(path.resolve())
        files.append(path)
    missing = [p for p in files if not p.exists()]
    if missing:
        raise FileNotFoundError("Allowlisted files missing: " + ", ".join(str(p) for p in missing))
    return sorted(files, key=lambda p: p.relative_to(ROOT).as_posix())


def scan_files(files: list[Path]) -> dict:
    findings = []
    scanned = 0
    for path in files:
        scanned += 1
        rel = path.relative_to(ROOT).as_posix()
        if path.suffix.lower() in {".png", ".pdf"}:
            data = path.read_bytes()
            text = data.decode("latin-1", errors="ignore")
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        for rule_name, pattern, severity in SECRET_RULES:
            if pattern.search(text):
                findings.append({"file": rel, "rule": rule_name, "severity": severity})
    critical = [f for f in findings if f["severity"] == "critical"]
    return {
        "scanned_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "files_scanned": scanned,
        "rules": [{"rule": name, "severity": severity} for name, _, severity in SECRET_RULES],
        "findings": findings,
        "finding_count": len(findings),
        "critical_finding_count": len(critical),
        "passed": not critical,
        "excluded_categories": {**EXCLUDED_DIRS, **{k: v for k, v in EXCLUDED_FILES.items()},
                                **{ext: "prohibited extension" for ext in sorted(EXCLUDED_EXTENSIONS)}},
        "note": "Findings record file path and rule category only; no secret values are stored.",
    }


def build_manifest(files: list[Path], audit: dict) -> dict:
    entries = []
    total_bytes = 0
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        size = path.stat().st_size
        total_bytes += size
        entries.append({"path": rel, "bytes": size, "sha256": sha256_file(path)})
    return {
        "project": "CampusIQ — Intelligent College Helpdesk Assistant",
        "generated_at_utc": audit["scanned_at_utc"],
        "package_version": "1.0.0",
        "total_files": len(entries) + 1,  # + this manifest
        "total_uncompressed_bytes": total_bytes + 0,  # manifest size unknown until written; see note
        "files": entries,
        "excluded": {**EXCLUDED_DIRS, **EXCLUDED_FILES,
                     **{ext: "prohibited extension" for ext in sorted(EXCLUDED_EXTENSIONS)}},
        "security_scan": {"passed": audit["passed"], "critical_finding_count": audit["critical_finding_count"],
                          "audit": "reports/package_audit.json"},
        "note": ("submission_manifest.json lists every packaged file except itself; its own hash is "
                 "intentionally not recorded to avoid self-reference."),
    }


def write_archive(files: list[Path], manifest: dict) -> dict:
    if ARCHIVE.exists():
        ARCHIVE.unlink()
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            rel = path.relative_to(ROOT).as_posix()
            info = zipfile.ZipInfo(rel, date_time=FIXED_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
        info = zipfile.ZipInfo(MANIFEST_NAME, date_time=FIXED_TIMESTAMP)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        archive.writestr(info, manifest_bytes)
    CHECKSUM.write_text(sha256_file(ARCHIVE) + "  campusiq_submission.zip\n", encoding="utf-8")
    return {"archive": str(ARCHIVE), "bytes": ARCHIVE.stat().st_size, "sha256": sha256_file(ARCHIVE)}


def verify_archive() -> dict:
    problems: list[str] = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        if archive.testzip() is not None:
            problems.append("testzip() reported a corrupt member")
        names = archive.namelist()
        if len(names) != len(set(names)):
            problems.append("duplicate archive paths")
        for name in names:
            if name.startswith("/") or "\\" in name or ".." in name.split("/"):
                problems.append(f"unsafe archive path: {name}")
            parts = name.split("/")
            if any(part in EXCLUDED_DIRS for part in parts):
                problems.append(f"prohibited directory in archive: {name}")
            if Path(name).suffix.lower() in EXCLUDED_EXTENSIONS and name != MANIFEST_NAME:
                problems.append(f"prohibited extension in archive: {name}")
            if name == ARCHIVE.name or name.endswith(".zip"):
                problems.append(f"archive contains an archive: {name}")
        missing = [m for m in MANDATORY if m not in names]
        if missing:
            problems.append("missing mandatory deliverables: " + ", ".join(missing))
        manifest = json.loads(archive.read(MANIFEST_NAME).decode("utf-8"))
        listed = {entry["path"] for entry in manifest["files"]}
        if listed | {MANIFEST_NAME} != set(names):
            problems.append("manifest file set does not match archive contents (excluding manifest itself)")
        for entry in manifest["files"]:
            data = archive.read(entry["path"])
            if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
                problems.append(f"hash/size mismatch for packaged file: {entry['path']}")
            source = ROOT / entry["path"]
            if not source.exists() or sha256_file(source) != entry["sha256"]:
                problems.append(f"packaged file differs from source: {entry['path']}")
    return {
        "archive": str(ARCHIVE.relative_to(ROOT)),
        "archive_bytes": ARCHIVE.stat().st_size,
        "sha256": sha256_file(ARCHIVE),
        "members": len(names),
        "mandatory_present": not any("missing mandatory" in p for p in problems),
        "problems": problems,
        "status": "passed" if not problems else "failed",
    }


def main() -> None:
    verify_only = "--verify-only" in sys.argv
    files = collect_files()
    audit = scan_files(files)
    AUDIT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"security_scan": {"files": audit["files_scanned"], "findings": audit["finding_count"],
                                        "critical": audit["critical_finding_count"], "passed": audit["passed"],
                                        "audit": "reports/package_audit.json"}}, indent=2))
    if not audit["passed"]:
        raise SystemExit("Critical security findings; packaging aborted. See reports/package_audit.json.")
    if verify_only:
        if not ARCHIVE.exists():
            raise SystemExit("Archive does not exist yet; run without --verify-only first.")
        print(json.dumps(verify_archive(), indent=2))
        return
    manifest = build_manifest(files, audit)
    built = write_archive(files, manifest)
    verification = verify_archive()
    print(json.dumps({"built": built, "verification": verification}, indent=2))
    if verification["status"] != "passed":
        raise SystemExit("Archive verification failed: " + "; ".join(verification["problems"]))


if __name__ == "__main__":
    main()
