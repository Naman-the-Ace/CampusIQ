from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DATA = ROOT / "data"

try:
    from scripts.report_sections import SECTION_BUILDERS, build_sections
except ImportError:  # running as `python scripts/build_report.py`
    from report_sections import SECTION_BUILDERS, build_sections

INPUT_FILES = {
    "results_summary": REPORTS / "results_summary.json",
    "evaluation_results": REPORTS / "evaluation_results.csv",
    "error_analysis": REPORTS / "error_analysis.csv",
    "evaluation_config": REPORTS / "evaluation_config.json",
    "calibration_summary": REPORTS / "calibration_summary.json",
    "latency": REPORTS / "latency.json",
    "dataset_audit": REPORTS / "dataset_audit.json",
    "dataset_manifest": DATA / "dataset_manifest.json",
    "knowledge_base": DATA / "knowledge_base.json",
    "pytest_xml": REPORTS / "pytest_results.xml",
    "screenshot_manifest": REPORTS / "screenshots" / "capture_manifest.json",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(read_text(path))


def require_mapping(value: Any, label: str, keys: Iterable[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    missing = [key for key in keys if key not in value]
    if missing:
        raise ValueError(f"{label} is missing required keys: {missing}")
    return value


def missing_inputs() -> list[str]:
    return [name for name, path in INPUT_FILES.items() if not path.exists()]


def load_inputs() -> dict[str, Any]:
    missing = missing_inputs()
    if missing:
        raise FileNotFoundError("Missing required report inputs: " + ", ".join(missing))
    summary = require_mapping(load_json(INPUT_FILES["results_summary"]), "results_summary", [
        "status", "metadata", "evaluation_configuration", "dataset_manifest", "retrieval",
        "answerable", "ambiguous", "oos", "overall", "wilson_95", "ablation", "error_analysis", "figures",
    ])
    if summary["status"] != "completed":
        raise ValueError(f"results_summary status is {summary['status']!r}, expected 'completed'")
    config = require_mapping(load_json(INPUT_FILES["evaluation_config"]), "evaluation_config", [
        "configuration_sha256", "configuration", "dataset_sha256", "test_revision_used",
    ])
    if config["test_revision_used"] is not False:
        raise ValueError("evaluation_config indicates final test was used for calibration")
    latency = require_mapping(load_json(INPUT_FILES["latency"]), "latency", [
        "status", "environment", "measurement", "model_initialization_seconds",
        "knowledge_base_index_construction_seconds", "retrieval_latency_ms", "end_to_end_latency_ms",
    ])
    if latency["status"] != "completed":
        raise ValueError(f"latency status is {latency['status']!r}, expected 'completed'")
    calibration = require_mapping(load_json(INPUT_FILES["calibration_summary"]), "calibration_summary", [
        "status", "development_rows", "selected_thresholds", "selected_oos_guard", "without_guard", "with_guard",
        "final_test_used_for_calibration",
    ])
    if calibration["status"] != "completed" or calibration["final_test_used_for_calibration"] is not False:
        raise ValueError("calibration_summary must be completed and development-only")
    audit = require_mapping(load_json(INPUT_FILES["dataset_audit"]), "dataset_audit", [
        "status", "counts", "query_type_counts", "test_answerable_categories", "dev_test_overlap_count",
        "oos_evaluation_overlap_count", "typo_checks", "hashes",
    ])
    if audit["status"] != "passed":
        raise ValueError(f"dataset_audit status is {audit['status']!r}, expected 'passed'")
    manifest = require_mapping(load_json(INPUT_FILES["dataset_manifest"]), "dataset_manifest", [
        "sha256", "knowledge_base_self_consistency",
    ])
    self_audit = require_mapping(manifest["knowledge_base_self_consistency"], "self_consistency", [
        "status", "formulations", "rank_one_passed",
    ])
    if self_audit["status"] != "passed" or self_audit["rank_one_passed"] != self_audit["formulations"]:
        raise ValueError("knowledge-base self-consistency audit did not pass for every formulation")
    kb = load_json(INPUT_FILES["knowledge_base"])
    if not isinstance(kb, list) or not kb:
        raise ValueError("knowledge_base must be a non-empty JSON list")
    screenshots = require_mapping(load_json(INPUT_FILES["screenshot_manifest"]), "screenshot_manifest", [
        "status", "required_files", "captured", "missing_required",
    ])
    if screenshots["status"] != "completed" or screenshots["missing_required"]:
        raise ValueError("screenshot capture manifest is incomplete")
    error_rows = list(csv.DictReader((INPUT_FILES["error_analysis"]).open(encoding="utf-8")))
    if not error_rows:
        raise ValueError("error_analysis.csv contains no rows")
    evaluation_rows = list(csv.DictReader((INPUT_FILES["evaluation_results"]).open(encoding="utf-8")))
    if not evaluation_rows:
        raise ValueError("evaluation_results.csv contains no rows")
    return {
        "summary": summary,
        "config": config,
        "latency": latency,
        "calibration": calibration,
        "audit": audit,
        "manifest": manifest,
        "knowledge_base": kb,
        "screenshots": screenshots,
        "error_rows": error_rows,
        "evaluation_rows": evaluation_rows,
        "test_results": parse_junit(INPUT_FILES["pytest_xml"]),
    }


def parse_junit(path: Path) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    suites = root.findall(".//testsuite")
    if not suites:
        raise ValueError(f"No testsuite elements found in {path}")
    tests = int(sum(int(suite.attrib.get("tests", "0")) for suite in suites))
    failures = int(sum(int(suite.attrib.get("failures", "0")) for suite in suites))
    errors = int(sum(int(suite.attrib.get("errors", "0")) for suite in suites))
    skipped = int(sum(int(suite.attrib.get("skipped", "0")) for suite in suites))
    time_seconds = sum(float(suite.attrib.get("time", "0")) for suite in suites)
    cases = []
    by_class: Counter[str] = Counter()
    failed_names: list[str] = []
    for case in root.findall(".//testcase"):
        classname = case.attrib.get("classname", "")
        name = case.attrib.get("name", "")
        status = "passed"
        if case.find("failure") is not None:
            status = "failed"
            failed_names.append(f"{classname}::{name}")
        elif case.find("error") is not None:
            status = "error"
            failed_names.append(f"{classname}::{name}")
        elif case.find("skipped") is not None:
            status = "skipped"
        by_class[classname] += 1
        cases.append({
            "classname": classname,
            "name": name,
            "time": float(case.attrib.get("time", "0")),
            "status": status,
        })
    return {
        "source": str(path.relative_to(ROOT)),
        "tests": tests,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "passed": tests - failures - errors - skipped,
        "time_seconds": time_seconds,
        "failed_names": failed_names,
        "by_class": dict(sorted(by_class.items())),
        "cases": cases,
    }


def pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{float(value) * 100:.{digits}f}%"


def score(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def milliseconds(value: Any, digits: int = 2) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f} ms"


def seconds(value: Any, digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f} s"


def integer(value: Any) -> str:
    if value is None:
        return "N/A"
    return str(int(value))


def cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    header = [cell(header) for header in headers]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


def wilson_interval(summary: dict[str, Any], key: str) -> str:
    interval = summary["wilson_95"][key]
    return f"{pct(interval['lower'])}–{pct(interval['upper'])} ({interval['successes']}/{interval['n']})"


def category_counts(knowledge_base: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(record["category"] for record in knowledge_base)
    return dict(sorted(counts.items()))


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def run_compile_check() -> None:
    for name in ("build_report.py", "report_sections.py"):
        completed = subprocess.run(
            [sys.executable, "-m", "py_compile", str(ROOT / "scripts" / name)],
            cwd=ROOT, capture_output=True, text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip())


def find_browser() -> str | None:
    import os
    candidates = [shutil.which(name) for name in ("chrome", "msedge", "chromium", "chromium-browser")]
    for env_name in ("CHROME_PATH", "EDGE_PATH"):
        candidates.append(os.environ.get(env_name))
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    program_files_x86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    local_app_data = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    fixed = [
        program_files / "Google" / "Chrome" / "Application" / "chrome.exe",
        program_files_x86 / "Google" / "Chrome" / "Application" / "chrome.exe",
        local_app_data / "Google" / "Chrome" / "Application" / "chrome.exe",
        program_files / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        program_files_x86 / "Microsoft" / "Edge" / "Application" / "msedge.exe",
    ]
    for candidate in fixed:
        if candidate.exists():
            return str(candidate)
    return None


def build_readme(inputs: dict[str, Any]) -> str:
    summary = inputs["summary"]
    config = inputs["config"]["configuration"]
    retrieval_cfg = config["retrieval"]
    confidence_cfg = config["confidence"]
    retrieval = summary["retrieval"]
    answerable = summary["answerable"]
    ambiguous = summary["ambiguous"]
    oos = summary["oos"]
    overall = summary["overall"]
    latency = inputs["latency"]
    tests = inputs["test_results"]
    audit = inputs["audit"]
    manifest = inputs["manifest"]
    screenshots = inputs["screenshots"]
    error_stats = summary["error_analysis"]
    categories = category_counts(inputs["knowledge_base"])
    kb_hash = summary["metadata"]["knowledge_base_sha256"]
    config_hash = summary["metadata"]["configuration_sha256"]

    retrieval_rows = [
        ("Top-1 accuracy", score(retrieval["top1_accuracy"]), wilson_interval(summary, "top1_accuracy")),
        ("Recall@3", score(retrieval["recall_at_3"]), wilson_interval(summary, "recall_at_3")),
        ("MRR@3", score(retrieval["mrr_at_3"]), "—"),
        ("Category accuracy", score(retrieval["category_accuracy"]), wilson_interval(summary, "category_accuracy")),
        ("Answerable coverage", score(answerable["coverage"]), wilson_interval(summary, "answerable_coverage")),
        ("Correct answer rate", score(answerable["correct_answer_rate"]), wilson_interval(summary, "correct_answer_rate")),
        ("Answer precision", score(overall["answer_precision"]), wilson_interval(summary, "answer_precision")),
        ("Clarification recall", score(ambiguous["clarification_recall"]), wilson_interval(summary, "clarification_recall")),
        ("OOS rejection recall", score(oos["rejection_recall"]), wilson_interval(summary, "oos_rejection_recall")),
        ("OOS rejection precision", score(oos["rejection_precision"]), wilson_interval(summary, "oos_rejection_precision")),
        ("OOS false acceptance", score(oos["false_acceptance_rate"]), "—"),
        ("Macro F1", score(overall["macro_f1"]), "—"),
    ]
    ablation_rows = []
    descriptions = summary["ablation"]["descriptions"]
    for name, values in summary["ablation"]["retrieval"].items():
        ablation_rows.append((
            name, descriptions.get(name, name), score(values["top1_accuracy"]),
            score(values["recall_at_3"]), score(values["mrr_at_3"]), score(values["category_accuracy"]),
        ))
    hash_rows = [(name, digest) for name, digest in manifest["sha256"].items()]
    screenshot_rows = [(item["file"], integer(item["bytes"]), item["sha256"][:16] + "…") for item in screenshots["captured"]]
    class_rows = [(classname, integer(count)) for classname, count in tests["by_class"].items()]
    category_rows = [(category, integer(count)) for category, count in categories.items()]
    latency_env = latency["environment"]
    return rf"""# CampusIQ — Intelligent College Helpdesk Assistant

CampusIQ is a CPU-only, offline-after-setup college helpdesk prototype. It retrieves answers exclusively from an external fictional JSON FAQ knowledge base, combines sentence embeddings with word and character TF-IDF, and makes a calibrated ANSWER / CLARIFY / REJECT decision. The same backend powers the Streamlit UI, CLI, tests, calibration, and final evaluation.

> **Fictional demonstration data only.** All institutional policies, contacts, dates, statistics, facilities, and FAQ answers are fictional CampusIQ Demo College data. Do not treat them as real institutional information.

## Key measured results

All values below are generated from `reports/results_summary.json`, `reports/latency.json`, and `reports/pytest_results.xml` for the frozen final test. No final-test result was used for calibration.

| Metric | Final value | 95% Wilson interval (where applicable) |
|---|---|---|
{chr(10).join('| ' + ' | '.join(row) + ' |' for row in retrieval_rows)}

| Test layer | Result |
|---|---|
| JUnit tests | {integer(tests['tests'])} executed, {integer(tests['passed'])} passed, {integer(tests['failures'])} failed, {integer(tests['errors'])} errors, {integer(tests['skipped'])} skipped |
| JUnit duration | {seconds(tests['time_seconds'], 2)} |
| Retrieval latency mean / P95 | {milliseconds(latency['retrieval_latency_ms']['mean'])} / {milliseconds(latency['retrieval_latency_ms']['p95'])} |
| End-to-end latency mean / P95 | {milliseconds(latency['end_to_end_latency_ms']['mean'])} / {milliseconds(latency['end_to_end_latency_ms']['p95'])} |
| Model initialization | {seconds(latency['model_initialization_seconds'], 4)} |
| KB index construction | {seconds(latency['knowledge_base_index_construction_seconds'], 4)} |

### Retrieval ablation

| Configuration | Description | Top-1 | Recall@3 | MRR@3 | Category accuracy |
|---|---|---|---|---|---|
{chr(10).join('| ' + ' | '.join(row) + ' |' for row in ablation_rows)}

## Features

- External JSON knowledge base with validation, atomic writes, backups, SHA-256 hashing, and CSV import support.
- Deterministic three-track preprocessing: dense text, word tokens, and character text.
- Conservative dictionary-guarded typo correction using local NLTK corpora and RapidFuzz Damerau-Levenshtein distance.
- Hybrid retrieval over 384-dimensional local `all-MiniLM-L6-v2` embeddings plus word TF-IDF and character TF-IDF.
- Ordered decision gates for reject, OOS guard, short-query ambiguity, top-two margin ambiguity, answer, and clarify.
- Streamlit three-tab app: Student Helpdesk, Knowledge Base Manager, Evaluation Dashboard.
- CLI for the same shared assistant.
- Development-only calibration and one frozen final evaluation.
- Automated tests, figures, error analysis, latency benchmark, and real browser screenshots.

## Architecture

```text
Student query
  -> QueryPreprocessor (normalize, shorthand, typo correction, three tracks)
  -> HybridRetriever
       -> SentenceEmbeddingEngine (local all-MiniLM-L6-v2, CPU)
       -> TfidfEngine word track
       -> TfidfEngine character track
       -> weighted hybrid score = {score(retrieval_cfg['semantic_weight'], 2)}*semantic
          + {score(retrieval_cfg['word_weight'], 2)}*word + {score(retrieval_cfg['character_weight'], 2)}*character
  -> ConfidenceHandler
       reject if top score < {score(confidence_cfg['reject_threshold'], 2)}
       OOS guard if enabled: exemplar cosine >= {score(confidence_cfg['oos_guard']['minimum_similarity'], 2)}
          and (exemplar cosine - best FAQ cosine) >= {score(confidence_cfg['oos_guard']['minimum_score_gap'], 2)}
       clarify if short intent has competing categories or top-two margin < {score(confidence_cfg['minimum_score_margin'], 2)}
       answer if top score >= {score(confidence_cfg['answer_threshold'], 2)}
       otherwise clarify
  -> ANSWER / CLARIFY / REJECT shown in UI and CLI
```

Scores are similarities, not probabilities.

## Repository layout

```text
app.py                     Streamlit UI
src/assistant.py           Shared assistant used by UI, CLI, tests, evaluation
src/preprocessor.py        Normalization and three-track preprocessing
src/typo_corrector.py      Conservative typo correction
src/retrieval/             Embedding, TF-IDF, and hybrid retriever
src/decision/              Confidence and decision gates
src/evaluation/            Metrics, evaluator, calibrator, error analysis, figures
src/kb_loader.py           JSON KB validation, hashing, atomic add
scripts/                   Setup, audit, freeze, evaluation, calibration, screenshots, report, packaging
data/                      Frozen KB, demo policy, dev/test/OOS datasets, manifest
config/settings.yaml       Calibrated runtime configuration
tests/                     Pytest suite
reports/                   Results, figures, screenshots, latency, calibration, report outputs
```

## Requirements

- Python 3.12 (the evaluated environment reports {summary['metadata']['python']}).
- CPU execution; the configured device is `{config['model']['device']}`.
- Windows PowerShell, Linux, or macOS.
- Initial asset setup requires network once; application runtime is offline.

Runtime pins are in `requirements.txt`; test/browser pins are in `requirements-dev.txt`. Exact installed versions are recorded in `reports/installed_versions.txt`.

## Setup

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe scripts\setup_assets.py
```

Linux/macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python scripts/setup_assets.py
```

The CPU-only PyTorch install above is explicit; `config/settings.yaml` also forces `device: cpu`.

## Run

Offline runtime environment:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:NLTK_DATA = (Resolve-Path .nltk_data).Path
.\.venv\Scripts\streamlit.exe run app.py
```

CLI:

```powershell
.\.venv\Scripts\python.exe -m src.cli --query "What is the appliction fee for admission?" --show-scores
.\.venv\Scripts\python.exe -m src.cli --query "Book a train ticket to Jaipur." --mode hybrid
```

Knowledge-base validation and import:

```powershell
.\.venv\Scripts\python.exe scripts\import_faqs.py --validate-only
.\.venv\Scripts\python.exe scripts\import_faqs.py data\faq_import_template.csv --dry-run
```

Tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports\pytest_results.xml
```

Latest executed JUnit summary: {integer(tests['tests'])} tests, {integer(tests['passed'])} passed, {integer(tests['failures'])} failures, {integer(tests['errors'])} errors, {integer(tests['skipped'])} skipped.

| Test class | Tests |
|---|---|
{chr(10).join('| ' + ' | '.join(row) + ' |' for row in class_rows)}

## Data and integrity

| Dataset | Count |
|---|---|
| Knowledge base FAQs | {integer(audit['counts']['knowledge_base'])} |
| Development queries | {integer(audit['counts']['dev'])} |
| Frozen final test queries | {integer(audit['counts']['test'])} |
| OOS exemplars | {integer(audit['counts']['oos_exemplars'])} |
| KB formulations | {integer(manifest['knowledge_base_self_consistency']['formulations'])} |
| Self-retrieval rank-one passes | {integer(manifest['knowledge_base_self_consistency']['rank_one_passed'])} |
| Dev/test overlap | {integer(audit['dev_test_overlap_count'])} |
| OOS/evaluation overlap | {integer(audit['oos_evaluation_overlap_count'])} |

| Category | FAQs |
|---|---|
{chr(10).join('| ' + ' | '.join(row) + ' |' for row in category_rows)}

Frozen SHA-256 hashes:

| File | SHA-256 |
|---|---|
{chr(10).join('| ' + ' | '.join(row) + ' |' for row in hash_rows)}

Evaluated KB SHA-256: `{kb_hash}`. Calibrated configuration SHA-256: `{config_hash}`.

## Screenshots

Real browser captures are in `reports/screenshots/`; see `capture_manifest.json` for hashes and byte counts.

| File | Bytes | SHA-256 prefix |
|---|---|---|
{chr(10).join('| ' + ' | '.join(row) + ' |' for row in screenshot_rows)}

## Limitations

Measured final limitations remain visible rather than tuned away: ambiguous clarification recall is {pct(ambiguous['clarification_recall'])} with false-answer rate {pct(ambiguous['false_answer_rate'])}; OOS rejection recall is {pct(oos['rejection_recall'])} with {pct(oos['false_acceptance_rate'])} false acceptance, including hard-OOS recall {pct(oos['by_difficulty']['hard']['rejection_recall'])}. Error analysis contains {integer(error_stats['actual_error_count'])} actual errors and {integer(error_stats['near_miss_count'])} near misses.

## Reproducibility

- Regenerate reports: `python scripts/build_report.py`
- Verify frozen hashes: `python scripts/freeze_datasets.py --verify-only`
- Validate KB: `python scripts/import_faqs.py --validate-only`
- Full tests: `python -m pytest -q --junitxml=reports/pytest_results.xml`
- Package: `python scripts/package_submission.py`

Development calibration used `data/dev_queries.csv` only (`reports/calibration_summary.json`); the frozen final test was executed once and not used for threshold selection.

## AI disclosure

AI assistance was used for code architecture, implementation, debugging, documentation scaffolding, and packaging scripts. All final decisions, retrieved answers, dataset content, metrics, screenshots, tests, and report claims were produced or verified by executing this repository. No LLM is used at runtime; every displayed answer comes from the JSON knowledge base.
"""


def build_technical_report(inputs: dict[str, Any]) -> str:
    return build_sections(inputs)


def section_word_counts(inputs: dict[str, Any]) -> dict[str, int]:
    return {
        f"{number}. {title}": word_count(builder(inputs))
        for number, title, builder in SECTION_BUILDERS
    }


PDF_CSS = """
@page { size: A4; margin: 2cm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 11pt; line-height: 1.45; color: #1a1a1a; }
h1 { font-size: 20pt; border-bottom: 3px solid #1f4e79; padding-bottom: 6px; }
h2 { font-size: 15pt; color: #1f4e79; border-bottom: 1px solid #b0c4de; padding-bottom: 3px; margin-top: 22px; page-break-after: avoid; }
h3 { font-size: 12pt; color: #2e5f8a; margin-top: 16px; page-break-after: avoid; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f2f2f2; padding: 1px 4px; border-radius: 3px; }
pre { background: #f5f5f5; border: 1px solid #ddd; border-radius: 4px; padding: 8px; overflow-x: auto; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; font-size: 9.5pt; }
th, td { border: 1px solid #999; padding: 4px 6px; text-align: left; }
th { background: #dbeafe; }
blockquote { border-left: 4px solid #f59e0b; background: #fffbeb; margin: 10px 0; padding: 6px 12px; }
ul, ol { margin: 6px 0; }
"""


def render_pdf(markdown_path: Path, pdf_path: Path) -> dict[str, Any]:
    pandoc = shutil.which("pandoc")
    if not pandoc:
        raise RuntimeError("pandoc is not installed or not on PATH")
    browser = find_browser()
    if not browser:
        raise RuntimeError("No local Chromium/Edge browser found for print-to-PDF")
    html_path = pdf_path.with_suffix(".html")
    css_path = pdf_path.with_suffix(".css")
    css_path.write_text(PDF_CSS, encoding="utf-8")
    html_completed = subprocess.run(
        [pandoc, str(markdown_path), "--standalone",
         "--css", css_path.name, "--output", str(html_path)],
        cwd=ROOT, capture_output=True, text=True,
    )
    if html_completed.returncode != 0:
        raise RuntimeError(html_completed.stderr.strip())
    pdf_completed = subprocess.run(
        [browser, "--headless=new", "--disable-gpu", "--no-sandbox", "--prefer-css-page-size",
         "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_path.as_uri()],
        cwd=ROOT, capture_output=True, text=True,
    )
    if pdf_completed.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(pdf_completed.stderr.strip() or "Chromium print-to-PDF failed")
    return {
        "method": f"pandoc -> HTML -> {Path(browser).name} --headless --print-to-pdf",
        "pandoc": Path(pandoc).name, "browser": Path(browser).name,
        "html": str(html_path.relative_to(ROOT)),
    }


def verify_pdf(pdf_path: Path, report_text: str) -> dict[str, Any]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    text = "".join(page.extract_text() or "" for page in reader.pages)
    section_heads = re.findall(r"^## (.+)$", report_text, flags=re.M)
    missing_sections = [head for head in section_heads if head not in text]
    probes = {
        "fictional_data_disclaimer": "fictional" in text.lower() and "CampusIQ Demo College" in text,
        "references": "Reimers" in text and "References" in text,
        "ai_disclosure": "AI assistance disclosure" in text,
        "code_block": "HybridRetriever" in text,
    }
    return {
        "opens": True,
        "pages": len(reader.pages),
        "missing_sections": missing_sections,
        "checks": probes,
        "status": "passed" if not missing_sections and all(probes.values()) else "failed",
    }


def write_test_results(inputs: dict[str, Any]) -> dict[str, Any]:
    tests = inputs["test_results"]
    payload = {
        "source": tests["source"],
        "generated_from": "reports/pytest_results.xml",
        "total": tests["tests"],
        "passed": tests["passed"],
        "failed": tests["failures"],
        "errors": tests["errors"],
        "skipped": tests["skipped"],
        "duration_seconds": round(tests["time_seconds"], 4),
        "by_class": tests["by_class"],
        "failed_tests": tests["failed_names"],
    }
    (REPORTS / "test_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def package_versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    names = ("torch", "sentence-transformers", "scikit-learn", "nltk", "rapidfuzz",
             "streamlit", "pandas", "numpy", "PyYAML", "matplotlib", "pypdf", "PyMuPDF")
    versions = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def write_report_build(inputs: dict[str, Any], report_text: str, pdf_method: dict[str, Any], pdf_verification: dict[str, Any]) -> dict[str, Any]:
    report_md = REPORTS / "technical_report.md"
    report_pdf = REPORTS / "technical_report.pdf"
    payload = {
        "generated_at_utc": utc_now(),
        "outputs": {
            "markdown": {"path": str(report_md.relative_to(ROOT)), "sha256": sha256_file(report_md), "words": word_count(report_text)},
            "pdf": {"path": str(report_pdf.relative_to(ROOT)), "sha256": sha256_file(report_pdf), "pages": pdf_verification.get("pages")},
            "readme": {"path": "README.md", "sha256": sha256_file(ROOT / "README.md")},
            "test_results": {"path": "reports/test_results.json", "sha256": sha256_file(REPORTS / "test_results.json")},
        },
        "report_sections": section_word_counts(inputs),
        "report_total_words": word_count(report_text),
        "source_artifacts": {name: sha256_file(path) for name, path in INPUT_FILES.items()},
        "pdf_generation": {**pdf_method, "verification": pdf_verification},
        "environment": {"python": sys.version.split()[0], "platform": sys.platform, "packages": package_versions()},
    }
    (REPORTS / "report_build.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    run_compile_check()
    inputs = load_inputs()
    readme = build_readme(inputs)
    output = ROOT / "README.md"
    output.write_text(readme, encoding="utf-8")
    report = build_technical_report(inputs)
    report_output = REPORTS / "technical_report.md"
    report_output.write_text(report, encoding="utf-8")
    test_results = write_test_results(inputs)
    pdf_path = REPORTS / "technical_report.pdf"
    pdf_method = render_pdf(report_output, pdf_path)
    pdf_verification = verify_pdf(pdf_path, report)
    report_build = write_report_build(inputs, report, pdf_method, pdf_verification)
    print(json.dumps({
        "status": "readme_report_pdf_and_metadata_written",
        "path": str(output.relative_to(ROOT)),
        "words": word_count(readme),
        "report_path": str(report_output.relative_to(ROOT)),
        "report_words": word_count(report),
        "report_sections": len(SECTION_BUILDERS),
        "pdf_path": str(pdf_path.relative_to(ROOT)),
        "pdf_pages": pdf_verification["pages"],
        "pdf_verification": pdf_verification["status"],
        "test_results_path": "reports/test_results.json",
        "report_build_path": "reports/report_build.json",
        "report_build_words": report_build["report_total_words"],
        "missing_inputs": missing_inputs(),
        "tests": {key: test_results[key] for key in ("total", "passed", "failed", "errors", "skipped")},
    }, indent=2))


if __name__ == "__main__":
    main()
