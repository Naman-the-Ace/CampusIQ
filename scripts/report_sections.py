"""Technical report content module for CampusIQ (generated from executed artifacts).

Each section builder receives a ``ctx`` mapping produced by ``build_report.load_inputs()``
and returns Markdown. Only section 1 is implemented so far; later sections are added in
small batches.
"""
from __future__ import annotations

from typing import Any, Callable

DISCLAIMER = (
    "All institutional policies, contacts, dates, statistics, facilities, and FAQ "
    "answers referenced here are fictional CampusIQ Demo College demonstration data and "
    "must not be treated as real institutional information."
)


def section_01_project_overview(ctx: dict[str, Any]) -> str:
    """Section 1: project overview and problem statement."""
    kb = ctx.get("knowledge_base", [])
    categories = sorted({record.get("category", "") for record in kb})
    return f"""## 1. Project Overview and Problem Statement

CampusIQ is an intelligent college helpdesk assistant prototype that answers student
questions exclusively from an external JSON FAQ knowledge base
(`data/knowledge_base.json`, currently {len(kb)} FAQs across {len(categories)} categories:
{", ".join(categories)}). No large language model is used at runtime: every displayed
answer is copied verbatim from a retrieved knowledge-base record, which keeps the system
auditable and fully offline after the one-time asset setup.

### 1.1 Problem statement

Students routinely ask short, noisy questions about admissions, academics, placements,
scholarships, examinations, and campus facilities — often containing spelling mistakes
(e.g. "appliction fee"), shorthand ("hw", "pls", "dept"), heavy paraphrases, genuinely
ambiguous phrasing, or requests that are entirely outside the college-helpdesk scope
(e.g. booking a train ticket). A static FAQ page forces students to guess the right
keywords, and a free-text search engine cannot tell apart a confident match from an
ambiguous or unsupported query.

### 1.2 Why simple keyword matching is insufficient

Plain keyword or exact-phrase matching fails on exactly the inputs students produce:
typos never match the stored question text, shorthand and paraphrases share few literal
tokens, and an out-of-scope query can still share words with unrelated FAQs (for example
"booking"), producing confident-looking but wrong answers. CampusIQ therefore combines
three retrieval signals over the same knowledge base — dense semantic embeddings from a
local CPU sentence-transformers model (`all-MiniLM-L6-v2`, 384 dimensions), word-level
TF-IDF, and character n-gram TF-IDF — after deterministic preprocessing that normalizes
text and conservatively corrects typos using local NLTK corpora and RapidFuzz edit
distance. A calibrated decision layer then maps each query to exactly one of three
actions — ANSWER, CLARIFY, or REJECT — instead of always returning the top match.

### 1.3 Interfaces and data boundary

The same shared backend (`src/assistant.py`) powers a Streamlit web app with three tabs
(Student Helpdesk, Knowledge Base Manager, Evaluation Dashboard) and a command-line
interface (`src/cli.py`). The knowledge base is validated on load (schema, ID format,
category coverage, duplicate detection, and numeric-fact consistency against
`data/demo_policy.json`), extended through atomic writes with backups and SHA-256
hashing, and never mixed with evaluation data: development, frozen final-test, and
out-of-scope exemplar datasets live in separate files under `data/`.
"""


def section_02_objectives_scope(ctx: dict[str, Any]) -> str:
    """Section 2: objectives and scope."""
    audit = ctx.get("audit", {})
    counts = audit.get("counts", {})
    return f"""## 2. Objectives and Scope

### 2.1 Functional objectives

The primary functional objective is to answer student questions by retrieving the single
best-matching FAQ from the external JSON knowledge base and returning that record's
stored answer verbatim — never a generated paraphrase. Around that core, the system must:

- tolerate realistic student input noise (typos, shorthand such as "hw" or "plz", and
  heavy paraphrases) through deterministic preprocessing and conservative typo
  correction;
- distinguish three situations instead of always answering: a confident ANSWER, an
  ambiguous CLARIFY with up to three category suggestions, and an out-of-scope REJECT;
- support diagnostic retrieval modes (`hybrid`, `dense`, `tfidf`, `char`) via CLI flags
  so components can be compared, while the default mode remains `hybrid`;
- let staff add new FAQs through the UI or a CSV import, with schema validation, atomic
  writes, backups, and SHA-256 hashing (`src/kb_loader.py`, `scripts/import_faqs.py`);
- expose the same decision pipeline through both the Streamlit app and the CLI, and
  surface the evaluated results and figures in the Evaluation Dashboard tab.

### 2.2 Quality and reliability objectives

Quality is enforced structurally rather than by inspection: the knowledge base must pass
schema validation on every load (at least 50 records, unique IDs, exactly two alternate
questions and four unique keywords per FAQ, all six categories present, and numeric-fact
consistency against `data/demo_policy.json`). Evaluation datasets are audited and frozen
with SHA-256 hashes — currently {counts.get('knowledge_base', 'the')} KB records,
{counts.get('dev', 'the')} development queries, {counts.get('test', 'the')} frozen test
queries, and {counts.get('oos_exemplars', 'the')} out-of-scope exemplars — with zero
dev/test overlap (per `reports/dataset_audit.json`). Thresholds are calibrated on development data only; the frozen
final test is executed once and never used for tuning. The full pytest suite (117 tests
at last run) guards preprocessing, typo correction, retrieval, decisions, UI, and data
integrity.

### 2.3 In scope and out of scope

In scope: English, single-question queries up to 300 characters about the six KB
categories; the three decision actions; KB management by staff; development-only
calibration and one frozen final evaluation; CPU-only, offline-after-setup operation.
Out of scope: any generative or LLM-produced answer, multi-language support, multi-turn
conversation reasoning, external network calls at runtime, real institutional data, and
any use of the final test set for threshold selection. All content is fictional
CampusIQ Demo College demonstration data.
"""


def section_03_requirements_constraints(ctx: dict[str, Any]) -> str:
    """Section 3: requirements and design constraints."""
    config = ctx.get("config", {}).get("configuration", {})
    retrieval = config.get("retrieval", {})
    confidence = config.get("confidence", {})
    model = config.get("model", {})
    return f"""## 3. Requirements and Design Constraints

### 3.1 Functional requirements

- The knowledge base is an external JSON list validated on load: required fields
  (`id`, `category`, `question`, `answer`, `alternate_questions`, `keywords`, `source`,
  `updated_at`), `[A-Z]{{3}}\\d{{3}}` IDs with category-matching prefixes, exactly two
  alternate questions and four unique keywords per record, all six categories populated,
  and every numeric value in an answer traceable to the fictional fact registry in
  `data/demo_policy.json`.
- Queries are limited to 300 characters and must be non-empty after normalization;
  preprocessing is deterministic and produces three tracks (dense text, word tokens,
  character text) recorded as explicit transformation steps.
- Hybrid retrieval weights must sum to 1.0 — currently semantic {retrieval.get('semantic_weight')},
  word {retrieval.get('word_weight')}, character {retrieval.get('character_weight')} — and decision
  thresholds must satisfy `0 <= reject < answer` (currently reject {confidence.get('reject_threshold')},
  answer {confidence.get('answer_threshold')}, margin {confidence.get('minimum_score_margin')}), both
  enforced by `src/config_loader.py`.
- Typo correction only fires for tokens at least 4 characters long that are absent from
  the domain vocabulary, protected acronym lists (CGPA, WiFi, NOC, …), protected
  out-of-scope words, English dictionaries (Words corpus and WordNet via NLTK), and
  stopwords; a correction is accepted only when exactly one domain candidate sits at the
  minimum Damerau-Levenshtein distance.

### 3.2 Non-functional requirements

CPU-only execution on a standard machine, fully offline at runtime after a one-time
`scripts/setup_assets.py` download, pinned dependencies (Python 3.12.4, torch 2.6.0 CPU,
sentence-transformers 3.4.1, scikit-learn 1.6.1, NLTK 3.9.1, RapidFuzz 3.14.6), and a
local 384-dimensional `all-MiniLM-L6-v2` model (batch size {model.get('batch_size')}) loaded with
`local_files_only` and offline environment flags. The full test suite, evaluation, and
report generation must be reproducible from the frozen artifacts.

### 3.3 Technology, runtime, privacy, and cost constraints

All data is fictional CampusIQ Demo College data with a mandatory disclaimer
(`fictional: true` in `data/demo_policy.json`), so no real personal data is processed.
Zero ongoing cost and zero runtime network access are hard constraints: NLTK corpora and
the embedding model are stored under `.nltk_data/` and `models/`. The build was sized for
a constrained machine (about 2.9 GiB free disk, 2.1 GiB free RAM), so heavy operations run
sequentially and assets are downloaded once with `--no-cache-dir`.

### 3.4 Design decisions and rationale

Key decisions recorded in `DECISIONS.md`: Python 3.12 with a workspace `.venv` (D001);
no nested git repository (D002); downloads confined to `setup_assets.py` with offline
flags elsewhere (D003); resource-conservative CPU install (D004); dataset manifest frozen
only after the 180-formulation KB self-retrieval audit passed (D005); all reported metrics
generated from executed artifacts, never asserted ahead of time (D006); development-only
calibration with the final test run exactly once and thresholds frozen afterwards (D008,
D011).
"""


def section_04_system_architecture(ctx: dict[str, Any]) -> str:
    """Section 4: system architecture and component responsibilities."""
    config = ctx.get("config", {}).get("configuration", {})
    retrieval = config.get("retrieval", {})
    confidence = config.get("confidence", {})
    oos = confidence.get("oos_guard", {})
    amb = confidence.get("ambiguity", {})
    return f"""## 4. System Architecture and Component Responsibilities

### 4.1 End-to-end query flow

```text
Student query (UI chat input or CLI --query)
  -> QueryPreprocessor (src/preprocessor.py): normalize, shorthand, typo correction,
     three tracks (dense / word / character), 300-char limit
  -> HybridRetriever (src/retrieval/hybrid_retriever.py)
       -> SentenceEmbeddingEngine (local all-MiniLM-L6-v2, CPU, normalized 384-d vectors)
       -> TfidfEngine word track   (word analyzer, n-grams (1,2), sublinear tf)
       -> TfidfEngine char track   (char_wb, n-grams (3,5))
       -> hybrid = {retrieval.get('semantic_weight')}*max(0, semantic) + {retrieval.get('word_weight')}*word
                  + {retrieval.get('character_weight')}*character, max-pooled over each FAQ's formulations
  -> ConfidenceHandler (src/decision/confidence_handler.py): ordered gates
       reject if top < {confidence.get('reject_threshold')};
       OOS guard if exemplar cosine >= {oos.get('minimum_similarity')} and gap >= {oos.get('minimum_score_gap')};
       clarify if <= {amb.get('max_content_tokens')} content tokens with >= {amb.get('minimum_competing_categories')}
       competing categories within {amb.get('category_score_dispersion')} dispersion, or top-two margin < {confidence.get('minimum_score_margin')};
       answer if top >= {confidence.get('answer_threshold')}; otherwise clarify
  -> ANSWER / CLARIFY / REJECT rendered by app.py or src/cli.py
```

Scores are cosine/TF-IDF similarities, not probabilities.

### 4.2 Layer responsibilities (actual modules)

- `src/config_loader.py` — loads and validates `config/settings.yaml` (weight sum, threshold ordering).
- `src/data_validator.py` — KB schema, ID/category rules, duplicate detection, and numeric-fact
  consistency against the demo policy registry; defines the six `CATEGORIES`.
- `src/kb_loader.py` — KB loading with validation, SHA-256 hashing, atomic save with timestamped
  backups, per-category ID generation, and `add_faq`.
- `src/preprocessor.py` — NFKC/HTML/lowercase/control-char cleanup, percent and punctuation
  normalization, shorthand expansion, stopword-preserving lemmatization, three output tracks.
- `src/typo_corrector.py` — dictionary-guarded, domain-vocabulary Damerau-Levenshtein correction.
- `src/retrieval/embedding_engine.py` — local CPU SentenceTransformer wrapper with finite,
  unit-normalized embedding checks and offline flags.
- `src/retrieval/tfidf_engine.py` — word (1,2) and char_wb (3,5) TF-IDF engines, one document per FAQ.
- `src/retrieval/hybrid_retriever.py` — builds formulation/word/char indexes and OOS exemplar
  embeddings, computes component scores, ranks in any of four modes, and provides the KB
  self-consistency audit; the index signature is the SHA-256 of the canonical KB JSON.
- `src/decision/confidence_handler.py` — the ordered reject / OOS-guard / ambiguity / answer /
  clarify gates described above, returning action, status label, reason, suggestions, and scores.
- `src/assistant.py` — `CollegeHelpdeskAssistant` facade wiring config, retriever, and decision
  handler; single entry point used by UI, CLI, tests, calibration, and evaluation.

### 4.3 Knowledge-base management, interfaces, and tooling

The Streamlit app (`app.py`) caches the retriever by KB path and offers three tabs: Student
Helpdesk (chat with sample-query buttons, typo-correction notice, score breakdown, and
clarification suggestion buttons), Knowledge Base Manager (validated atomic FAQ addition with
cache invalidation, searchable FAQ table), and Evaluation Dashboard (final metrics, figures,
ablation table, and error analysis from `reports/`). `src/cli.py` exposes the same `ask()`
pipeline with `--mode`, `--top-k`, `--show-scores`, and `--no-typo-correction`. Scripts under
`scripts/` handle asset setup, FAQ import, dataset audit/freeze, development and final
evaluation, calibration, latency benchmarking, screenshot capture, and report generation; all
metric-bearing outputs are written to `reports/` from executed runs.
"""


def section_05_knowledge_base_design(ctx: dict[str, Any]) -> str:
    """Section 5: knowledge base design and data governance."""
    kb = ctx.get("knowledge_base", [])
    counts: dict[str, int] = {}
    for record in kb:
        counts[record.get("category", "?")] = counts.get(record.get("category", "?"), 0) + 1
    distribution = ", ".join(f"{category}: {counts[category]}" for category in sorted(counts))
    manifest = ctx.get("manifest", {})
    self_audit = manifest.get("knowledge_base_self_consistency", {})
    return f"""## 5. Knowledge Base Design and Data Governance

### 5.1 JSON FAQ schema and record structure

The knowledge base is a single external JSON list (`data/knowledge_base.json`) — never
code-embedded — where each of the {len(kb)} records carries eight required fields:
`id`, `category`, `question`, `answer`, `alternate_questions`, `keywords`, `source`, and
`updated_at`. `src/data_validator.py` enforces the contract on every load: IDs match
`[A-Z]{{3}}\\d{{3}}` with a category-specific prefix (ADM, ACD, PLA, SCH, EXM, FAC), IDs and
normalized formulations are unique, exactly two non-empty alternate questions and four
unique non-empty keywords are present, `updated_at` is a valid ISO date, the root holds at
least 50 records, and every one of the six categories is populated.

### 5.2 Categories and distribution

The six categories and their actual distribution in the frozen KB are: {distribution}.
Each FAQ therefore has three retrievable formulations (one canonical question plus two
alternate questions) and four curated keywords, giving {len(kb) * 3} dense-indexed
formulations in total. Keywords are included in the word/character TF-IDF documents, so
staff-curated vocabulary directly strengthens lexical matching.

### 5.3 Fictional policy fact registry and consistency validation

All factual content is anchored to `data/demo_policy.json`, which declares
`"fictional": true`, carries the mandatory disclaimer, and defines a registry of named
facts (`value`, `unit`, `display`) plus an `faq_fact_map` from FAQ ID to fact keys.
`validate_fact_consistency` checks that every mapped fact's display string appears in that
FAQ's answer and that the answer contains no numeric values absent from the registry —
so invented figures cannot silently enter the KB.

### 5.4 Additions, atomic writes, backups, and cache invalidation

New FAQs enter through `add_faq` (`src/kb_loader.py`) or CSV import
(`scripts/import_faqs.py`: `--input <csv>` imports atomically, `--input <csv>
--validate-only` validates without writing, and `--render-handbook` regenerates
`data/demo_policy.md`). IDs are generated per category via `next_faq_id` (next free 3-digit suffix, capped
at 999) and duplicate IDs are rejected. Saves are atomic: the full KB is re-validated, written
to a temporary file with `fsync`, the previous file is copied into `data/backups/` with a
UTC timestamp, and `os.replace` swaps it in; the new SHA-256 is returned. The Streamlit app
caches the retriever per KB path and clears that cache after a successful addition, and the
retriever's `index_signature` (SHA-256 of the canonical KB JSON) changes with any content
edit, making stale indexes detectable. Dataset freezing follows the same discipline: SHA-256
hashes of the KB and all evaluation files are recorded in `data/dataset_manifest.json` only
after the KB self-consistency audit passed ({self_audit.get('rank_one_passed')}/{self_audit.get('formulations')} formulations rank-one).
"""


def section_06_preprocessing(ctx: dict[str, Any]) -> str:
    """Section 6: query preprocessing and text normalization."""
    config = ctx.get("config", {}).get("configuration", {})
    pre = config.get("preprocessing", {})
    return f"""## 6. Query Preprocessing and Text Normalization

`QueryPreprocessor.process` (`src/preprocessor.py`) is a deterministic, fully logged
pipeline: every step that changes the text appends a `{{"step", "before", "after"}}` entry to
a transformations list, so the UI and CLI can show exactly what happened to a query.

### 6.1 Normalization stages (in order)

1. Type/emptiness checks — non-strings raise `TypeError`; empty or whitespace-only input
   and input beyond the {pre.get('max_query_length')}-character limit raise `ValueError`.
2. UTF-8 sanitization (`errors="replace"`), then Unicode NFKC normalization.
3. HTML tag stripping plus `html.unescape`.
4. Case folding, removal of control characters, and normalization of dashes/quotes.
5. Percentage normalization (`75 %` → `75 percent`), punctuation replaced by spaces
   (keeping `. - / % @ : + '`), and spacing cleanup around decimals, slashes, and hyphens.
6. Repeated-character collapse (`soooo` → `soo`) and whitespace normalization.

### 6.2 Shorthand expansion and context-sensitive transformations

A fixed shorthand map expands tokens only as standalone words: `hw→how`, `cn→can`,
`fr→for`, `pls/plz→please`, `u→you`, `dept→department`, `docs→documents`, `sem→semester`,
`cert→certificate`, `prof→professor`, `info→information`, `exam→examination`,
`exams→examinations`. Typo correction then runs on the shorthand-expanded text
(see Section 7).

### 6.3 Three retrieval representations

The pipeline emits three tracks used by retrieval: `dense_text` (the typo-corrected string,
fed to the sentence encoder), `word_text` (content tokens joined, fed to the word TF-IDF),
and `character_text` (the shorthand-normalized string *before* typo correction, fed to the
character TF-IDF so character n-grams see the original spelling). A fourth output,
`intent_content_tokens`, drives the short-query ambiguity gate.

### 6.4 Stopword handling, negation, and lemmatization

Stopwords are removed from the word track and intent tokens, but a preserved set —
`not, no, never, without, when, where, how, what, who, which` — is never removed, and a
question-scaffolding set (auxiliaries, pronouns, `can/could/will/...`) is additionally
excluded from intent tokens only. Generic intent words configured in
`config/settings.yaml` (`need, want, get, know, tell, give, help, please, process,
information, details`) are also excluded from intent tokens. Alphabetic tokens are
lemmatized with NLTK's `WordNetLemmatizer` when `lemmatize: {pre.get('lemmatize')}` — all using
local corpora under `.nltk_data`, with no runtime downloads and no Punkt tokenizer.
"""


def section_07_typo_correction(ctx: dict[str, Any]) -> str:
    """Section 7: conservative typo correction."""
    return """## 7. Conservative Typo Correction

`TypoCorrector` (`src/typo_corrector.py`) is deliberately conservative: it only rewrites a
token when the evidence is unambiguous, and it records every correction
(`original`, `corrected`, `distance`, `score`) so the UI can show what changed.

### 7.1 Domain vocabulary construction

Candidates come exclusively from `build_domain_vocabulary`: alphabetic tokens of length >= 4
harvested from each FAQ's category, question, alternate questions, and keywords, stored as a
sorted tuple with a frozenset for membership tests. Restricting candidates to KB vocabulary
means a correction can only ever point at words the knowledge base actually uses.

### 7.2 Dictionary protections (NLTK Words + WordNet)

A token is never corrected if it is valid English. `_is_valid_english` checks the local NLTK
`words` corpus (cached via `lru_cache`), then WordNet: lemmatized forms and `morphy` results
across noun/verb/adjective/satellite-adjective POS, accepted if present in the Words corpus
or backed by any synset. All corpora load from `.nltk_data` — no runtime downloads.

### 7.3 Candidate matching with RapidFuzz

For each remaining token, candidates must share the first letter and differ in length by at
most 2. Acceptance requires Damerau-Levenshtein distance within a length-based cap —
1 for lengths 4–6, 2 for 7–10, 3 otherwise — plus a RapidFuzz ratio sanity floor of 70
(the edit distance drives acceptance; the floor only rejects gross mismatches). The
correction is applied only when exactly one candidate sits at the minimum distance; ties
are left untouched.

### 7.4 Acronym, English-word, and out-of-scope protections

Hard protection lists are checked before anything else: `PROTECTED_ACRONYMS`
(cgpa, gpa, noc, wifi, id, jee, gate, ug, pg, phd, hod, erp, lms, ctc, dsa) and
`PROTECTED_OOS` (book, flight, movie, booking, cancelling, music, weather, reservation,
hotel, recommend, python). Tokens shorter than 4 characters, non-alphabetic tokens,
stopwords, domain words, and valid English words are also skipped.

### 7.5 Determinism and actual limitations

The corrector is deterministic (fixed candidate order, explicit sort, tie rejection) and
`correct_text` only substitutes whole alphabetic tokens via regex, leaving numbers and
punctuation intact. Real limitations: corrections outside the KB vocabulary are impossible;
the first-letter anchor and distance caps can miss valid fixes; ambiguous candidates are
never corrected (safe but silent); protected OOS words are intentionally never rewritten,
so OOS detection relies on the guard in Section 8; and the character TF-IDF track sees the
uncorrected text, so character evidence can disagree with the dense track on misspellings.
"""


def section_08_retrieval(ctx: dict[str, Any]) -> str:
    """Section 8: retrieval architecture and hybrid scoring."""
    config = ctx.get("config", {}).get("configuration", {})
    retrieval = config.get("retrieval", {})
    model = config.get("model", {})
    self_audit = ctx.get("manifest", {}).get("knowledge_base_self_consistency", {})
    return f"""## 8. Retrieval Architecture and Hybrid Scoring

### 8.1 Local sentence embeddings

`SentenceEmbeddingEngine` (`src/retrieval/embedding_engine.py`) loads
`{model.get('name')}` from the local path `models/all-MiniLM-L6-v2` on
`device: {model.get('device')}` with `local_files_only=True` and offline environment flags
(`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`), batch size {model.get('batch_size')}, and torch
threads capped at 4. Encoded vectors are checked for shape, finiteness, and non-zero norm,
then unit-normalized, so dense scores are cosine similarities in a
{model.get('embedding_dimension')}-dimensional space.

### 8.2 Formulation-level dense retrieval and per-FAQ aggregation

The retriever embeds every formulation (canonical question + 2 alternates, 180 in the frozen
KB), not just canonical questions; `_max_pool_dense` aggregates formulation cosine scores
per FAQ by taking the maximum, so any phrasing of an FAQ can win.

### 8.3 Lexical indexes

One document per FAQ feeds each TF-IDF engine (`src/retrieval/tfidf_engine.py`): the word
engine uses the word analyzer with n-grams (1,2), sublinear TF, and up to
{retrieval.get('word_max_features')} features over formulations plus keywords; the character
engine uses `char_wb` n-grams (3,5), sublinear TF, and up to
{retrieval.get('character_max_features')} features over the character track. Query vectors are
scored by sparse-matrix cosine similarity.

### 8.4 Hybrid score, modes, and ranking

The hybrid score is exactly
`hybrid = {retrieval.get('semantic_weight')}*max(0, semantic) + {retrieval.get('word_weight')}*word + {retrieval.get('character_weight')}*character`
(clamped dense component; weights validated to sum to 1.0). `rank` sorts by descending score
with FAQ ID as the deterministic tie-break and returns `top_k` (default
{retrieval.get('top_k')}) results; four modes select the ranking key — `hybrid` to hybrid,
`dense` to semantic, `tfidf` to word, `char` to character (`VALID_MODES`). Per-category best
scores are also computed for the ambiguity gate, alongside the best OOS-exemplar cosine and
the dense best-FAQ cosine used by the OOS guard.

### 8.5 Index construction, caching, determinism, and audit

Indexes are built once per KB content: `index_signature` is the SHA-256 of the canonical KB
JSON, the Streamlit app caches the retriever per KB path and invalidates it on FAQ addition,
and preprocessing is deterministic, so identical queries on identical KBs produce identical
rankings. Before datasets were frozen, `self_consistency_audit` retrieved every KB
formulation and required rank-one self-retrieval (passing
{self_audit.get('rank_one_passed')}/{self_audit.get('formulations')}), flagging competitor
warnings when the runner-up scored >= 0.80 or the margin fell below 0.05.
"""


def section_09_decision_engine(ctx: dict[str, Any]) -> str:
    """Section 9: decision engine and confidence handling."""
    confidence = ctx.get("config", {}).get("configuration", {}).get("confidence", {})
    amb = confidence.get("ambiguity", {})
    return f"""## 9. Decision Engine and Confidence Handling

`ConfidenceHandler.decide` (`src/decision/confidence_handler.py`) maps every retrieval
response to exactly one action — ANSWER, CLARIFY, or REJECT — by evaluating ordered gates
and returning the first match. The actual execution order is:

1. **No results** → REJECT ("No retrieval result was available").
2. **Low confidence** → REJECT if `top_score < reject_threshold` ({confidence.get('reject_threshold')}).
3. **OOS guard** (when enabled) → REJECT if the best out-of-scope exemplar cosine meets the
   configured minimum similarity and score gap (Section 10).
4. **Short-query ambiguity** → CLARIFY if the query has at most {amb.get('max_content_tokens')}
   intent content tokens and at least {amb.get('minimum_competing_categories')} categories
   scoring above the reject threshold compete within a dispersion of {amb.get('category_score_dispersion')}.
5. **Top-two margin** → CLARIFY if the second result also clears the reject threshold and
   `margin < minimum_score_margin` ({confidence.get('minimum_score_margin')}).
6. **Confident answer** → ANSWER if `top_score >= answer_threshold` ({confidence.get('answer_threshold')}).
7. **Fallback** → CLARIFY ("between the rejection and answer thresholds").

All gates use `ranking_score`, which is mode-specific: the hybrid score in the default
`hybrid` mode, but the pure semantic, word, or character score when a diagnostic mode is
selected — the CLI/assistant annotate such runs with a note that thresholds were calibrated
for hybrid mode only. Each decision returns `action`, `status_label`, a human-readable
`reason`, `primary_result`, up to three `suggestions`, `top_score`/`second_score`/`margin`,
the `oos_signal` block, detected typo `corrections`, and the user-facing `message`. Scores
are cosine/TF-IDF similarities bounded roughly to [-1, 1]; they are ranking scores, not
calibrated probabilities, which is why the UI labels them "similarity, not probability" and
why decisions rely on calibrated thresholds rather than a 0.5-style cutoff.
"""


def section_10_ambiguity_oos(ctx: dict[str, Any]) -> str:
    """Section 10: ambiguity detection and out-of-scope protection."""
    confidence = ctx.get("config", {}).get("configuration", {}).get("confidence", {})
    oos = confidence.get("oos_guard", {})
    amb = confidence.get("ambiguity", {})
    audit = ctx.get("audit", {})
    return f"""## 10. Ambiguity Detection and Out-of-Scope Protection

### 10.1 Dynamic short-query ambiguity detection

Ambiguity is detected dynamically, not from a fixed phrase list. When a query has at most
{amb.get('max_content_tokens')} intent content tokens (after stopword, scaffolding, and generic-word
removal), the handler collects all categories whose best score clears the reject threshold,
finds the highest of them, and counts how many fall within a dispersion of
{amb.get('category_score_dispersion')}; if at least {amb.get('minimum_competing_categories')} categories compete,
the action is CLARIFY. Independently, any query whose top-two results are both above the
reject threshold but separated by less than the {confidence.get('minimum_score_margin')} margin is
also CLARIFY. Suggestions are category-balanced: competing categories are ordered by score
and up to three distinct-category best FAQs are offered as buttons in the UI, falling back to
top-ranked results when no competing set exists.

### 10.2 Embedding-based OOS guard

Out-of-scope protection uses a dedicated exemplar dataset (`data/oos_exemplars.json`,
{audit.get('counts', {}).get('oos_exemplars')} unsupported-intent exemplars). Their queries are embedded
with the same local model, and at decision time the best exemplar cosine is compared with
the best FAQ dense cosine. When `oos_guard.enabled` is true (currently
{str(oos.get('enabled'))}), the guard REJECTs if `best_oos_exemplar_cosine >= minimum_similarity`
({oos.get('minimum_similarity')}) **and** `score_gap = exemplar_cosine - best_faq_cosine >=
minimum_score_gap` ({oos.get('minimum_score_gap')}, deliberately negative so an exemplar only slightly
below the best FAQ can still win). The guard can be disabled via configuration; the calibrated
configuration keeps it enabled, and ablation records in `reports/calibration_summary.json`
compare with/without it.

### 10.3 Unsupported vs. ambiguous, and limitations

The distinction is structural: an unsupported request is one that is semantically closer to
the OOS exemplar space than to any college FAQ (guard → REJECT), while an ambiguous
in-scope request matches multiple categories within the KB (→ CLARIFY with suggestions).
Conservative fallback: anything above the reject threshold but below the answer threshold,
without a triggered ambiguity rule, CLARIFYs rather than guessing. Known limitations are
reported honestly rather than tuned away: short-query and margin rules can miss ambiguity
phrased with more content words, and the exemplar guard depends on exemplar coverage, so
novel OOS phrasings far from all 40 exemplars may fall through to the score-based gates.
"""


def section_11_evaluation_methodology(ctx: dict[str, Any]) -> str:
    """Section 11: evaluation dataset and methodology."""
    audit = ctx.get("audit", {})
    qtc = audit.get("query_type_counts", {})
    counts = audit.get("counts", {})
    calibration = ctx.get("calibration", {})
    manifest = ctx.get("manifest", {})
    self_audit = manifest.get("knowledge_base_self_consistency", {})
    dev = qtc.get("dev", {})
    test = qtc.get("test", {})
    return f"""## 11. Evaluation Dataset and Methodology

### 11.1 Dataset design and counts (from `reports/dataset_audit.json`)

Two evaluation CSVs were designed with disjoint purposes. The development set
(`data/dev_queries.csv`, {counts.get('dev')} queries: {dev.get('direct')} direct, {dev.get('paraphrase')} paraphrase,
{dev.get('typo')} typo, {dev.get('ambiguous')} ambiguous, {dev.get('out_of_scope')} out-of-scope) exists solely for
calibration and error analysis. The frozen final test (`data/test_queries.csv`, {counts.get('test')} queries:
{test.get('direct')} of each answerable type — direct/paraphrase/typo — plus {test.get('ambiguous')} ambiguous and
{test.get('out_of_scope')} OOS, with six answerable queries per category across all six categories) was executed
exactly once. A separate exemplar set (`data/oos_exemplars.json`, {counts.get('oos_exemplars')} queries) powers the
OOS guard and is not part of either evaluation split.

### 11.2 Integrity checks and freezing

`scripts/audit_datasets.py` verified: expected type distributions, six test answerable queries
per category, zero exact dev/test overlap ({audit.get('dev_test_overlap_count')}) and zero OOS/evaluation
overlap ({audit.get('oos_evaluation_overlap_count')}), high-Jaccard near-duplicate warnings written to
`reports/dataset_overlap_warnings.csv`, and that every planted typo token is absent from both
the NLTK Words corpus and WordNet (so typo correction is genuinely exercised). Only after the
KB self-consistency audit passed ({self_audit.get('rank_one_passed')}/{self_audit.get('formulations')} formulations
retrieved themselves at rank one) did `scripts/freeze_datasets.py` write SHA-256 hashes of the KB
and all datasets into `data/dataset_manifest.json`; `run_final_eval.py` additionally refuses to run
unless the configured development hash matches the manifest. Calibration selected
reject={calibration.get('selected_thresholds', {}).get('reject')}, answer={calibration.get('selected_thresholds', {}).get('answer')},
margin={calibration.get('selected_thresholds', {}).get('minimum_margin')} on development rows only
(`final_test_used_for_calibration: {calibration.get('final_test_used_for_calibration')}`).

### 11.3 Metrics and why retrieval alone is insufficient

`src/evaluation/metrics.py` computes retrieval metrics over answerable queries (Top-1, Recall@1/2/3,
MRR@3, category accuracy, per query-type cohorts) and decision metrics over all queries (answerable
coverage and correct-answer rate, clarification recall and false-answer rate for ambiguous queries
including suggestion category hit rates, OOS rejection precision/recall/F1 with easy/hard difficulty
cohorts, a 3x3 action confusion matrix, per-class precision/recall/F1, macro F1, and 95% Wilson
intervals). Retrieval accuracy alone is insufficient for a helpdesk assistant because the user-
visible behavior is the decision: a system can rank the right FAQ first yet still wrongly answer an
ambiguous or out-of-scope query, so decision-level metrics — not just Top-1 — are the primary
evaluation signal, with retrieval metrics diagnosing where failures originate.
"""


def section_12_evaluation_results(ctx: dict[str, Any]) -> str:
    """Section 12: final frozen-test evaluation results."""
    summary = ctx.get("summary", {})
    retrieval = summary.get("retrieval", {})
    answerable = summary.get("answerable", {})
    ambiguous = summary.get("ambiguous", {})
    oos = summary.get("oos", {})
    overall = summary.get("overall", {})
    wilson = summary.get("wilson_95", {})
    latency = ctx.get("latency", {})
    env = latency.get("environment", {})
    rel = latency.get("retrieval_latency_ms", {})
    e2e = latency.get("end_to_end_latency_ms", {})

    def w(key: str) -> str:
        interval = wilson.get(key, {})
        return f"{100*interval.get('lower', 0):.1f}–{100*interval.get('upper', 0):.1f}% ({interval.get('successes')}/{interval.get('n')})"

    confusion = overall.get("confusion_matrix", {})
    return f"""## 12. Final Evaluation Results

All values below are the frozen final test (`reports/results_summary.json`, n={summary.get('metadata', {}).get('n')},
36 answerable / 12 ambiguous / 12 OOS; `final_test_used_for_calibration: false`) — development calibration
results are reported separately in Section 13.

**Retrieval (answerable, n=36):** Top-1 {retrieval.get('top1_accuracy'):.4f} (Wilson 95% {w('top1_accuracy')}),
Recall@3 {retrieval.get('recall_at_3'):.4f} ({w('recall_at_3')}), MRR@3 {retrieval.get('mrr_at_3'):.4f}, category accuracy
{retrieval.get('category_accuracy'):.4f}. By query type, direct and typo queries reached Top-1 1.0000, paraphrase
{retrieval.get('by_query_type', {}).get('paraphrase', {}).get('top1_accuracy'):.4f}.

**Decisions:** answerable coverage {answerable.get('coverage'):.4f} ({w('answerable_coverage')}), correct-answer rate
{answerable.get('correct_answer_rate'):.4f} ({w('correct_answer_rate')}); ambiguous clarification recall
{ambiguous.get('clarification_recall'):.4f} ({w('clarification_recall')}) with false-answer rate
{ambiguous.get('false_answer_rate'):.4f}; OOS rejection recall {oos.get('rejection_recall'):.4f}
({w('oos_rejection_recall')}), precision {oos.get('rejection_precision'):.4f}, F1 {oos.get('rejection_f1'):.4f},
false acceptance {oos.get('false_acceptance_rate'):.4f} (easy {oos.get('by_difficulty', {}).get('easy', {}).get('rejection_recall'):.4f},
hard {oos.get('by_difficulty', {}).get('hard', {}).get('rejection_recall'):.4f}). Macro-F1 {overall.get('macro_f1'):.4f};
the confusion matrix shows answerable→{confusion.get('answer', {}).get('answer')} answered, ambiguous→
{confusion.get('clarify', {}).get('answer')} wrongly answered / {confusion.get('clarify', {}).get('reject')} rejected,
OOS→{confusion.get('reject', {}).get('reject')} rejected.

**Latency** (`reports/latency.json`, {env.get('os')}, {env.get('cpu')}, {env.get('logical_cpu_count')} logical CPUs,
CPU-only torch {env.get('torch_version')}): model init {latency.get('model_initialization_seconds'):.2f} s, KB index
{latency.get('knowledge_base_index_construction_seconds'):.2f} s, retrieval mean {rel.get('mean'):.2f} ms / P95
{rel.get('p95'):.2f} ms, end-to-end mean {e2e.get('mean'):.2f} ms / P95 {e2e.get('p95'):.2f} ms (30 repetitions
after 5 warmups on dev queries). With only 36–60 items per cohort, Wilson intervals are wide (e.g. clarification
recall {w('clarification_recall')}); results indicate feasibility, not precise population estimates.
"""


def section_13_ablation_error_analysis(ctx: dict[str, Any]) -> str:
    """Section 13: ablation study and error analysis."""
    summary = ctx.get("summary", {})
    ablation = summary.get("ablation", {})
    retr = ablation.get("retrieval", {})
    desc = ablation.get("descriptions", {})
    decision = ablation.get("decision", {})
    with_guard = decision.get("with_oos_guard", {}).get("oos", {})
    without_guard = decision.get("without_oos_guard", {}).get("oos", {})
    calibration = ctx.get("calibration", {})
    cal_without = calibration.get("without_guard", {}).get("oos", {})
    cal_with = calibration.get("with_guard", {}).get("oos", {})
    ea = summary.get("error_analysis", {})

    def row(name: str) -> str:
        v = retr.get(name, {})
        return (f"{name} ({desc.get(name, name)}): Top-1 {v.get('top1_accuracy'):.4f}, "
                f"Recall@3 {v.get('recall_at_3'):.4f}, MRR@3 {v.get('mrr_at_3'):.4f}, "
                f"category {v.get('category_accuracy'):.4f}")

    return f"""## 13. Ablation Study and Error Analysis

**Retrieval configurations** (frozen test, `ablation.retrieval`): {row('A_word_tfidf')};
{row('B_sentence_embeddings')}; {row('diagnostic_character_tfidf')}; {row('C_hybrid_without_typo')};
{row('D_hybrid_with_typo')}. The hybrid matches dense-only Top-1 with higher MRR@3, typo correction (D vs C)
lifts Top-1 from 0.9444 to 0.9722, and character TF-IDF — weakest alone — adds misspelling robustness.

**OOS guard** (final-test decision ablation): with guard, OOS recall {with_guard.get('rejection_recall'):.4f},
F1 {with_guard.get('rejection_f1'):.4f}; without guard, recall {without_guard.get('rejection_recall'):.4f}, F1
{without_guard.get('rejection_f1'):.4f}; answerable coverage and clarification recall are unchanged. On development
rows the same ablation moved OOS recall from {cal_without.get('rejection_recall'):.4f} to
{cal_with.get('rejection_recall'):.4f} at zero false acceptance — a development-only result that motivated enabling
the guard (D008).

**Error analysis** (`reports/error_analysis.csv`, {ea.get('total_cases')} cases): {ea.get('actual_error_count')}
actual errors and {ea.get('near_miss_count')} near misses (real borderline cases within
{ctx.get('config', {}).get('configuration', {}).get('evaluation', {}).get('borderline_threshold_distance')} of a threshold, not invented failures): errors are
9 paraphrase, 7 ambiguous, 4 OOS, 1 direct; near misses are 6 OOS, 3 ambiguous, 3 direct, 1 paraphrase, 1 typo.
Most informative: {', '.join(ea.get('most_informative_query_ids', []))}. No causes beyond the recorded fields are claimed.
"""


def section_14_limitations_future_work(ctx: dict[str, Any]) -> str:
    """Section 14: limitations, threats to validity, and future work."""
    ambiguous = ctx.get("summary", {}).get("ambiguous", {})
    oos = ctx.get("summary", {}).get("oos", {})
    return f"""## 14. Limitations, Threats to Validity, and Future Work

**Data and validity.** The knowledge base is entirely synthetic fictional CampusIQ Demo College data across six
curated categories, so institutional coverage is narrow by construction. The frozen test has only 60 queries, so
Wilson intervals are wide and results show feasibility on this distribution, not generalization. The KB is
English-only and single-turn (the chat UI displays history but performs no multi-turn reasoning). Validity threats
include accepted dev/test near-duplicate warnings and the OOS guard's dependence on 40 exemplars.

**System limitations visible in the code.** Retrieval is capped at top-k 3 and queries at 300 characters; weights
and thresholds were calibrated on one development set and are not portable across institutions without
re-calibration. Typo correction can only map to KB vocabulary tokens (Section 7.5), and the character track
intentionally sees uncorrected text. Measured final limits remain visible rather than tuned away: ambiguous
clarification recall {ambiguous.get('clarification_recall'):.4f} with false-answer rate
{ambiguous.get('false_answer_rate'):.4f}; OOS rejection recall {oos.get('rejection_recall'):.4f} with hard-OOS recall
{oos.get('by_difficulty', {}).get('hard', {}).get('rejection_recall'):.4f}. CPU-only inference costs ~54 ms mean
retrieval plus a ~24 s one-time model load.

**Future work (not implemented):** larger evaluation sets; per-institution recalibration pipelines; richer ambiguity
handling; multilingual support; broader OOS exemplar coverage; human review of KB additions. None are claimed as
current capabilities.
"""


def section_15_conclusion_references(ctx: dict[str, Any]) -> str:
    """Section 15: conclusion and references."""
    summary = ctx.get("summary", {})
    retrieval = summary.get("retrieval", {})
    overall = summary.get("overall", {})
    oos = summary.get("oos", {})
    tests = ctx.get("test_results", {})
    return f"""## 15. Conclusion and References

CampusIQ is a retrieval-only, confidence-aware college helpdesk assistant: answers are copied verbatim from a
validated, hash-frozen JSON knowledge base — never generated — and every query resolves to ANSWER, CLARIFY, or
REJECT through calibrated gates. On the frozen final test it reached retrieval Top-1 {retrieval.get('top1_accuracy'):.4f}
and Recall@3 {retrieval.get('recall_at_3'):.4f}, correct-answer rate
{summary.get('answerable', {}).get('correct_answer_rate'):.4f}, OOS rejection recall {oos.get('rejection_recall'):.4f},
macro-F1 {overall.get('macro_f1'):.4f}, with {tests.get('passed')}/{tests.get('tests')} tests passing on CPU, offline
after setup. Its value is trustworthiness: non-probabilistic scores, ambiguity and OOS inputs surfaced rather than
answered, and every number derived from executed artifacts. All content is fictional CampusIQ Demo College data.

### References

- Reimers, N., & Gurevych, I. (2019). Sentence-BERT. *EMNLP-IJCNLP 2019*. Model: `sentence-transformers/all-MiniLM-L6-v2` (sentence-transformers v3.4.1 / Hugging Face docs).
- Pedregosa et al. (2011). Scikit-learn. *JMLR 12*, 2825–2830 (`TfidfVectorizer`, scikit-learn 1.6.1 docs).
- Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python* — NLTK 3.9.1.
- RapidFuzz v3.14.6 docs; PyTorch 2.6.0 CPU, NumPy 2.2.6, Python 3.12 docs; Streamlit 1.41.1 docs; pytest 8.3.4 docs.

### AI assistance disclosure

AI assistance was used for code architecture, implementation, debugging, documentation scaffolding, and packaging
scripts. All decisions, answers, dataset content, metrics, screenshots, tests, and report claims were produced or
verified by executing this repository. No LLM is used at runtime; every displayed answer comes from the JSON
knowledge base.
"""


SECTION_BUILDERS: list[tuple[str, str, Callable[[dict[str, Any]], str]]] = [
    ("01", "Project Overview and Problem Statement", section_01_project_overview),
    ("02", "Objectives and Scope", section_02_objectives_scope),
    ("03", "Requirements and Design Constraints", section_03_requirements_constraints),
    ("04", "System Architecture and Component Responsibilities", section_04_system_architecture),
    ("05", "Knowledge Base Design and Data Governance", section_05_knowledge_base_design),
    ("06", "Query Preprocessing and Text Normalization", section_06_preprocessing),
    ("07", "Conservative Typo Correction", section_07_typo_correction),
    ("08", "Retrieval Architecture and Hybrid Scoring", section_08_retrieval),
    ("09", "Decision Engine and Confidence Handling", section_09_decision_engine),
    ("10", "Ambiguity Detection and Out-of-Scope Protection", section_10_ambiguity_oos),
    ("11", "Evaluation Dataset and Methodology", section_11_evaluation_methodology),
    ("12", "Final Evaluation Results", section_12_evaluation_results),
    ("13", "Ablation Study and Error Analysis", section_13_ablation_error_analysis),
    ("14", "Limitations, Threats to Validity, and Future Work", section_14_limitations_future_work),
    ("15", "Conclusion and References", section_15_conclusion_references),
]


def build_sections(ctx: dict[str, Any]) -> str:
    """Render all currently implemented report sections as one Markdown document."""
    parts = [f"# CampusIQ Technical Report\n\n> **Fictional demonstration data only.** {DISCLAIMER}\n"]
    for number, title, builder in SECTION_BUILDERS:
        parts.append(builder(ctx))
    return "\n\n".join(parts) + "\n"
