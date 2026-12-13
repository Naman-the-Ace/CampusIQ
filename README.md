# CampusIQ — Intelligent College Helpdesk Assistant

CampusIQ is a CPU-only, offline-after-setup college helpdesk prototype. It retrieves answers exclusively from an external fictional JSON FAQ knowledge base, combines sentence embeddings with word and character TF-IDF, and makes a calibrated ANSWER / CLARIFY / REJECT decision. The same backend powers the Streamlit UI, CLI, tests, calibration, and final evaluation.

> **Fictional demonstration data only.** All institutional policies, contacts, dates, statistics, facilities, and FAQ answers are fictional CampusIQ Demo College data. Do not treat them as real institutional information.

## Key measured results

All values below are generated from `reports/results_summary.json`, `reports/latency.json`, and `reports/pytest_results.xml` for the frozen final test. No final-test result was used for calibration.

| Metric | Final value | 95% Wilson interval (where applicable) |
|---|---|---|
| Top-1 accuracy | 0.9722 | 85.83%–99.51% (35/36) |
| Recall@3 | 1.0000 | 90.36%–100.00% (36/36) |
| MRR@3 | 0.9861 | — |
| Category accuracy | 1.0000 | 90.36%–100.00% (36/36) |
| Answerable coverage | 0.7500 | 58.93%–86.25% (27/36) |
| Correct answer rate | 0.7222 | 56.01%–84.15% (26/36) |
| Answer precision | 0.8438 | 68.25%–93.14% (27/32) |
| Clarification recall | 0.4167 | 19.33%–68.05% (5/12) |
| OOS rejection recall | 0.6667 | 39.06%–86.19% (8/12) |
| OOS rejection precision | 0.8000 | 49.02%–94.33% (8/10) |
| OOS false acceptance | 0.0000 | — |
| Macro F1 | 0.6182 | — |

| Test layer | Result |
|---|---|
| JUnit tests | 117 executed, 117 passed, 0 failed, 0 errors, 0 skipped |
| JUnit duration | 145.40 s |
| Retrieval latency mean / P95 | 53.98 ms / 64.47 ms |
| End-to-end latency mean / P95 | 52.41 ms / 62.62 ms |
| Model initialization | 23.9911 s |
| KB index construction | 9.8732 s |

### Retrieval ablation

| Configuration | Description | Top-1 | Recall@3 | MRR@3 | Category accuracy |
|---|---|---|---|---|---|
| A_word_tfidf | Word TF-IDF only | 0.9444 | 1.0000 | 0.9722 | 0.9722 |
| B_sentence_embeddings | Sentence embeddings only | 0.9722 | 1.0000 | 0.9815 | 1.0000 |
| C_hybrid_without_typo | Hybrid without typo correction | 0.9444 | 1.0000 | 0.9722 | 0.9722 |
| D_hybrid_with_typo | Hybrid with typo correction | 0.9722 | 1.0000 | 0.9861 | 1.0000 |
| diagnostic_character_tfidf | Character TF-IDF diagnostic | 0.9167 | 0.9722 | 0.9444 | 0.9722 |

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
       -> weighted hybrid score = 0.75*semantic
          + 0.15*word + 0.10*character
  -> ConfidenceHandler
       reject if top score < 0.34
       OOS guard if enabled: exemplar cosine >= 0.45
          and (exemplar cosine - best FAQ cosine) >= -0.05
       clarify if short intent has competing categories or top-two margin < 0.04
       answer if top score >= 0.58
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

- Python 3.12 (the evaluated environment reports 3.12.4 (tags/v3.12.4:8e8a4ba, Jun  6 2024, 19:30:16) [MSC v.1940 64 bit (AMD64)]).
- CPU execution; the configured device is `cpu`.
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
.\.venv\Scripts\python.exe scripts\import_faqs.py --input data\faq_import_template.csv --validate-only
```

Tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q --junitxml=reports\pytest_results.xml
```

Latest executed JUnit summary: 117 tests, 117 passed, 0 failures, 0 errors, 0 skipped.

| Test class | Tests |
|---|---|
| tests.test_confidence | 10 |
| tests.test_data_integrity | 8 |
| tests.test_data_validator | 14 |
| tests.test_evaluation | 4 |
| tests.test_integration | 3 |
| tests.test_kb_loader | 7 |
| tests.test_preprocessor | 15 |
| tests.test_retriever | 11 |
| tests.test_typo_corrector | 38 |
| tests.test_ui | 7 |

## Data and integrity

| Dataset | Count |
|---|---|
| Knowledge base FAQs | 60 |
| Development queries | 48 |
| Frozen final test queries | 60 |
| OOS exemplars | 40 |
| KB formulations | 180 |
| Self-retrieval rank-one passes | 180 |
| Dev/test overlap | 0 |
| OOS/evaluation overlap | 0 |

| Category | FAQs |
|---|---|
| Academics | 10 |
| Admissions | 10 |
| Campus Facilities | 10 |
| Examinations | 10 |
| Placements | 10 |
| Scholarships | 10 |

Frozen SHA-256 hashes:

| File | SHA-256 |
|---|---|
| knowledge_base.json | 7c9bae3da9f02279c742d7e6b23563b94566da158b15b9e45c592a0f69ef0c5f |
| dev_queries.csv | 726f833edbb7c50021e104727d1ce41dcf316b33fe29a7daf7050238115534af |
| test_queries.csv | 97997faa8019d7f6068283023e877bf45690471146c0bec9e16d4c87e5523a8a |
| oos_exemplars.json | 2078576272383a1e638a07cb9aa95607ece4a422e82d2591a4ada13fcaf02299 |

Evaluated KB SHA-256: `7c9bae3da9f02279c742d7e6b23563b94566da158b15b9e45c592a0f69ef0c5f`. Calibrated configuration SHA-256: `bc480d863ce2b56e04c330587c3dc8fdf12478e94c22ccb2a59c10a375be3e4d`.

## Screenshots

Real browser captures are in `reports/screenshots/`; see `capture_manifest.json` for hashes and byte counts.

| File | Bytes | SHA-256 prefix |
|---|---|---|
| 01_main_interface.png | 21422 | f8703f5cc36be4be… |
| 02_high_confidence_answer.png | 33021 | 00d87c42165ce8b6… |
| 03_typo_correction.png | 31664 | f9128264048624f1… |
| 04_ambiguous_clarification.png | 32380 | 5e155e871c6e9777… |
| 05_unsupported_query_fallback.png | 28518 | d815e3f0da4c534d… |
| 07_evaluation_dashboard.png | 50348 | 1f77cd52d4613c27… |
| 06_live_kb_addition.png | 25260 | 7b89842f60c4892e… |
| 06b_new_faq_retrieval.png | 31891 | e4dfef855af9cf00… |

## Limitations

Measured final limitations remain visible rather than tuned away: ambiguous clarification recall is 41.67% with false-answer rate 41.67%; OOS rejection recall is 66.67% with 0.00% false acceptance, including hard-OOS recall 50.00%. Error analysis contains 21 actual errors and 14 near misses.

## Reproducibility

- Regenerate reports: `python scripts/build_report.py`
- Verify frozen hashes: `python scripts/freeze_datasets.py --verify-only`
- Validate KB: `python scripts/import_faqs.py --validate-only`
- Full tests: `python -m pytest -q --junitxml=reports/pytest_results.xml`
- Package: `python scripts/package_submission.py`

Development calibration used `data/dev_queries.csv` only (`reports/calibration_summary.json`); the frozen final test was executed once and not used for threshold selection.

## Demo video and screenshots

- Demo video: [reports/demo_video.mp4](reports/demo_video.mp4) — follow `reports/demo_script.md` for the exact 3–5 minute flow (direct, typo, paraphrase, ambiguous, OOS, live KB addition, dashboard).
- Real Streamlit/Chrome captures: `reports/screenshots/` with hashes in `reports/screenshots/capture_manifest.json`.

![Main interface](reports/screenshots/01_main_interface.png)
![High-confidence answer](reports/screenshots/02_high_confidence_answer.png)
![Typo correction](reports/screenshots/03_typo_correction.png)
![Ambiguous clarification](reports/screenshots/04_ambiguous_clarification.png)
![Unsupported query fallback](reports/screenshots/05_unsupported_query_fallback.png)
![Live KB addition](reports/screenshots/06_live_kb_addition.png)
![New FAQ retrieval](reports/screenshots/06b_new_faq_retrieval.png)
![Evaluation dashboard](reports/screenshots/07_evaluation_dashboard.png)

## GitHub and releases

- Repository: https://github.com/Naman-the-Ace/CampusIQ
- `main` contains the verified source, documentation, reports, tests evidence, screenshots, PDF, and demo video. Runtime assets (`models/`, `.nltk_data/`) are intentionally not on `main`; run `scripts/setup_assets.py` locally.
- `deploy/streamlit-cloud` contains the zero-cost Streamlit Community Cloud deployment: Git LFS runtime assets, CPU Torch extra index, and `.streamlit/config.toml`.
- The frozen verified submission archive is published as release asset `campusiq_submission.zip` with `campusiq_submission.zip.sha256` at tag `v1.0.0`; do not rebuild it after evaluation. Later README/code improvements are normal commits and do not mutate that ZIP.
- Update cadence: after any change run compile + pytest + `scripts/build_report.py` + `scripts/package_submission.py` audit locally, commit with a conventional message, push, tag releases, and let CI enforce checks.

## Deployment: Streamlit Community Cloud (zero cost)

Streamlit Community Cloud copies the whole repository and runs `streamlit run` from the repo root. It installs Python deps from `requirements.txt` and system deps from `packages.txt`; it does **not** run `scripts/setup_assets.py`. Therefore use branch **`deploy/streamlit-cloud`**, where the required `models/all-MiniLM-L6-v2` and `.nltk_data` assets are committed through Git LFS (Community Cloud supports Git LFS), and `requirements.txt` adds `--extra-index-url https://download.pytorch.org/whl/cpu` so Linux resolves CPU Torch (`torch 2.6.0+cpu` is available there).

Deploy steps:

1. In Streamlit Community Cloud, choose **Create app** → repository `Naman-the-Ace/CampusIQ`, branch `deploy/streamlit-cloud`, main file `app.py`, Python 3.12 if offered.
2. No secrets are required. The app sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `NLTK_DATA=.nltk_data` at startup and loads only local files.
3. Expected cold start is tens of seconds on first load because the model and indexes are built once and cached with `st.cache_resource`; subsequent queries are tens of milliseconds on CPU.
4. Known Community Cloud limits: Debian Linux, forward-slash paths, repo root is the working directory, US hosting, update rate limits, and free-tier resource limits. If the app hits resource limits, reboot it and keep `st.cache_resource`; do not add downloads at runtime.

If Community Cloud cannot clone LFS assets, reject the build, or exceed free resource limits, stop and report that limitation; do not move to paid hosting.

## Troubleshooting

- `Local embedding model is missing`: run `python scripts/setup_assets.py` once; never rely on runtime downloads.
- NLTK `LookupError`: ensure `NLTK_DATA` points to `.nltk_data` or run `setup_assets.py`.
- Windows paths: use forward slashes in deployed code; locally `.
ltk_data` paths are fine.
- KB changed: the dashboard warns when current KB SHA-256 differs from the evaluated hash; results always refer to the frozen evaluated KB.
- Similarity scores are not probabilities; ANSWER requires all gates to pass.

## AI disclosure

AI assistance was used for code architecture, implementation, debugging, documentation scaffolding, and packaging scripts. All final decisions, retrieved answers, dataset content, metrics, screenshots, tests, and report claims were produced or verified by executing this repository. No LLM is used at runtime; every displayed answer comes from the JSON knowledge base.
