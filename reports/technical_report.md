# CampusIQ Technical Report

> **Fictional demonstration data only.** All institutional policies, contacts, dates, statistics, facilities, and FAQ answers referenced here are fictional CampusIQ Demo College demonstration data and must not be treated as real institutional information.


## 1. Project Overview and Problem Statement

CampusIQ is an intelligent college helpdesk assistant prototype that answers student
questions exclusively from an external JSON FAQ knowledge base
(`data/knowledge_base.json`, currently 60 FAQs across 6 categories:
Academics, Admissions, Campus Facilities, Examinations, Placements, Scholarships). No large language model is used at runtime: every displayed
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


## 2. Objectives and Scope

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
with SHA-256 hashes — currently 60 KB records,
48 development queries, 60 frozen test
queries, and 40 out-of-scope exemplars — with zero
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


## 3. Requirements and Design Constraints

### 3.1 Functional requirements

- The knowledge base is an external JSON list validated on load: required fields
  (`id`, `category`, `question`, `answer`, `alternate_questions`, `keywords`, `source`,
  `updated_at`), `[A-Z]{3}\d{3}` IDs with category-matching prefixes, exactly two
  alternate questions and four unique keywords per record, all six categories populated,
  and every numeric value in an answer traceable to the fictional fact registry in
  `data/demo_policy.json`.
- Queries are limited to 300 characters and must be non-empty after normalization;
  preprocessing is deterministic and produces three tracks (dense text, word tokens,
  character text) recorded as explicit transformation steps.
- Hybrid retrieval weights must sum to 1.0 — currently semantic 0.75,
  word 0.15, character 0.1 — and decision
  thresholds must satisfy `0 <= reject < answer` (currently reject 0.34,
  answer 0.58, margin 0.04), both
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
local 384-dimensional `all-MiniLM-L6-v2` model (batch size 32) loaded with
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


## 4. System Architecture and Component Responsibilities

### 4.1 End-to-end query flow

```text
Student query (UI chat input or CLI --query)
  -> QueryPreprocessor (src/preprocessor.py): normalize, shorthand, typo correction,
     three tracks (dense / word / character), 300-char limit
  -> HybridRetriever (src/retrieval/hybrid_retriever.py)
       -> SentenceEmbeddingEngine (local all-MiniLM-L6-v2, CPU, normalized 384-d vectors)
       -> TfidfEngine word track   (word analyzer, n-grams (1,2), sublinear tf)
       -> TfidfEngine char track   (char_wb, n-grams (3,5))
       -> hybrid = 0.75*max(0, semantic) + 0.15*word
                  + 0.1*character, max-pooled over each FAQ's formulations
  -> ConfidenceHandler (src/decision/confidence_handler.py): ordered gates
       reject if top < 0.34;
       OOS guard if exemplar cosine >= 0.45 and gap >= -0.05;
       clarify if <= 2 content tokens with >= 2
       competing categories within 0.08 dispersion, or top-two margin < 0.04;
       answer if top >= 0.58; otherwise clarify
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


## 5. Knowledge Base Design and Data Governance

### 5.1 JSON FAQ schema and record structure

The knowledge base is a single external JSON list (`data/knowledge_base.json`) — never
code-embedded — where each of the 60 records carries eight required fields:
`id`, `category`, `question`, `answer`, `alternate_questions`, `keywords`, `source`, and
`updated_at`. `src/data_validator.py` enforces the contract on every load: IDs match
`[A-Z]{3}\d{3}` with a category-specific prefix (ADM, ACD, PLA, SCH, EXM, FAC), IDs and
normalized formulations are unique, exactly two non-empty alternate questions and four
unique non-empty keywords are present, `updated_at` is a valid ISO date, the root holds at
least 50 records, and every one of the six categories is populated.

### 5.2 Categories and distribution

The six categories and their actual distribution in the frozen KB are: Academics: 10, Admissions: 10, Campus Facilities: 10, Examinations: 10, Placements: 10, Scholarships: 10.
Each FAQ therefore has three retrievable formulations (one canonical question plus two
alternate questions) and four curated keywords, giving 180 dense-indexed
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
after the KB self-consistency audit passed (180/180 formulations rank-one).


## 6. Query Preprocessing and Text Normalization

`QueryPreprocessor.process` (`src/preprocessor.py`) is a deterministic, fully logged
pipeline: every step that changes the text appends a `{"step", "before", "after"}` entry to
a transformations list, so the UI and CLI can show exactly what happened to a query.

### 6.1 Normalization stages (in order)

1. Type/emptiness checks — non-strings raise `TypeError`; empty or whitespace-only input
   and input beyond the 300-character limit raise `ValueError`.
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
lemmatized with NLTK's `WordNetLemmatizer` when `lemmatize: True` — all using
local corpora under `.nltk_data`, with no runtime downloads and no Punkt tokenizer.


## 7. Conservative Typo Correction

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


## 8. Retrieval Architecture and Hybrid Scoring

### 8.1 Local sentence embeddings

`SentenceEmbeddingEngine` (`src/retrieval/embedding_engine.py`) loads
`sentence-transformers/all-MiniLM-L6-v2` from the local path `models/all-MiniLM-L6-v2` on
`device: cpu` with `local_files_only=True` and offline environment flags
(`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`), batch size 32, and torch
threads capped at 4. Encoded vectors are checked for shape, finiteness, and non-zero norm,
then unit-normalized, so dense scores are cosine similarities in a
384-dimensional space.

### 8.2 Formulation-level dense retrieval and per-FAQ aggregation

The retriever embeds every formulation (canonical question + 2 alternates, 180 in the frozen
KB), not just canonical questions; `_max_pool_dense` aggregates formulation cosine scores
per FAQ by taking the maximum, so any phrasing of an FAQ can win.

### 8.3 Lexical indexes

One document per FAQ feeds each TF-IDF engine (`src/retrieval/tfidf_engine.py`): the word
engine uses the word analyzer with n-grams (1,2), sublinear TF, and up to
10000 features over formulations plus keywords; the character
engine uses `char_wb` n-grams (3,5), sublinear TF, and up to
10000 features over the character track. Query vectors are
scored by sparse-matrix cosine similarity.

### 8.4 Hybrid score, modes, and ranking

The hybrid score is exactly
`hybrid = 0.75*max(0, semantic) + 0.15*word + 0.1*character`
(clamped dense component; weights validated to sum to 1.0). `rank` sorts by descending score
with FAQ ID as the deterministic tie-break and returns `top_k` (default
3) results; four modes select the ranking key — `hybrid` to hybrid,
`dense` to semantic, `tfidf` to word, `char` to character (`VALID_MODES`). Per-category best
scores are also computed for the ambiguity gate, alongside the best OOS-exemplar cosine and
the dense best-FAQ cosine used by the OOS guard.

### 8.5 Index construction, caching, determinism, and audit

Indexes are built once per KB content: `index_signature` is the SHA-256 of the canonical KB
JSON, the Streamlit app caches the retriever per KB path and invalidates it on FAQ addition,
and preprocessing is deterministic, so identical queries on identical KBs produce identical
rankings. Before datasets were frozen, `self_consistency_audit` retrieved every KB
formulation and required rank-one self-retrieval (passing
180/180), flagging competitor
warnings when the runner-up scored >= 0.80 or the margin fell below 0.05.


## 9. Decision Engine and Confidence Handling

`ConfidenceHandler.decide` (`src/decision/confidence_handler.py`) maps every retrieval
response to exactly one action — ANSWER, CLARIFY, or REJECT — by evaluating ordered gates
and returning the first match. The actual execution order is:

1. **No results** → REJECT ("No retrieval result was available").
2. **Low confidence** → REJECT if `top_score < reject_threshold` (0.34).
3. **OOS guard** (when enabled) → REJECT if the best out-of-scope exemplar cosine meets the
   configured minimum similarity and score gap (Section 10).
4. **Short-query ambiguity** → CLARIFY if the query has at most 2
   intent content tokens and at least 2 categories
   scoring above the reject threshold compete within a dispersion of 0.08.
5. **Top-two margin** → CLARIFY if the second result also clears the reject threshold and
   `margin < minimum_score_margin` (0.04).
6. **Confident answer** → ANSWER if `top_score >= answer_threshold` (0.58).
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


## 10. Ambiguity Detection and Out-of-Scope Protection

### 10.1 Dynamic short-query ambiguity detection

Ambiguity is detected dynamically, not from a fixed phrase list. When a query has at most
2 intent content tokens (after stopword, scaffolding, and generic-word
removal), the handler collects all categories whose best score clears the reject threshold,
finds the highest of them, and counts how many fall within a dispersion of
0.08; if at least 2 categories compete,
the action is CLARIFY. Independently, any query whose top-two results are both above the
reject threshold but separated by less than the 0.04 margin is
also CLARIFY. Suggestions are category-balanced: competing categories are ordered by score
and up to three distinct-category best FAQs are offered as buttons in the UI, falling back to
top-ranked results when no competing set exists.

### 10.2 Embedding-based OOS guard

Out-of-scope protection uses a dedicated exemplar dataset (`data/oos_exemplars.json`,
40 unsupported-intent exemplars). Their queries are embedded
with the same local model, and at decision time the best exemplar cosine is compared with
the best FAQ dense cosine. When `oos_guard.enabled` is true (currently
True), the guard REJECTs if `best_oos_exemplar_cosine >= minimum_similarity`
(0.45) **and** `score_gap = exemplar_cosine - best_faq_cosine >=
minimum_score_gap` (-0.05, deliberately negative so an exemplar only slightly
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


## 11. Evaluation Dataset and Methodology

### 11.1 Dataset design and counts (from `reports/dataset_audit.json`)

Two evaluation CSVs were designed with disjoint purposes. The development set
(`data/dev_queries.csv`, 48 queries: 8 direct, 8 paraphrase,
8 typo, 12 ambiguous, 12 out-of-scope) exists solely for
calibration and error analysis. The frozen final test (`data/test_queries.csv`, 60 queries:
12 of each answerable type — direct/paraphrase/typo — plus 12 ambiguous and
12 OOS, with six answerable queries per category across all six categories) was executed
exactly once. A separate exemplar set (`data/oos_exemplars.json`, 40 queries) powers the
OOS guard and is not part of either evaluation split.

### 11.2 Integrity checks and freezing

`scripts/audit_datasets.py` verified: expected type distributions, six test answerable queries
per category, zero exact dev/test overlap (0) and zero OOS/evaluation
overlap (0), high-Jaccard near-duplicate warnings written to
`reports/dataset_overlap_warnings.csv`, and that every planted typo token is absent from both
the NLTK Words corpus and WordNet (so typo correction is genuinely exercised). Only after the
KB self-consistency audit passed (180/180 formulations
retrieved themselves at rank one) did `scripts/freeze_datasets.py` write SHA-256 hashes of the KB
and all datasets into `data/dataset_manifest.json`; `run_final_eval.py` additionally refuses to run
unless the configured development hash matches the manifest. Calibration selected
reject=0.34, answer=0.58,
margin=0.04 on development rows only
(`final_test_used_for_calibration: False`).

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


## 12. Final Evaluation Results

All values below are the frozen final test (`reports/results_summary.json`, n=60,
36 answerable / 12 ambiguous / 12 OOS; `final_test_used_for_calibration: false`) — development calibration
results are reported separately in Section 13.

**Retrieval (answerable, n=36):** Top-1 0.9722 (Wilson 95% 85.8–99.5% (35/36)),
Recall@3 1.0000 (90.4–100.0% (36/36)), MRR@3 0.9861, category accuracy
1.0000. By query type, direct and typo queries reached Top-1 1.0000, paraphrase
0.9167.

**Decisions:** answerable coverage 0.7500 (58.9–86.2% (27/36)), correct-answer rate
0.7222 (56.0–84.2% (26/36)); ambiguous clarification recall
0.4167 (19.3–68.0% (5/12)) with false-answer rate
0.4167; OOS rejection recall 0.6667
(39.1–86.2% (8/12)), precision 0.8000, F1 0.7273,
false acceptance 0.0000 (easy 0.8333,
hard 0.5000). Macro-F1 0.6182;
the confusion matrix shows answerable→27 answered, ambiguous→
5 wrongly answered / 2 rejected,
OOS→8 rejected.

**Latency** (`reports/latency.json`, Windows-11-10.0.26300-SP0, Intel64 Family 6 Model 154 Stepping 3, GenuineIntel, 16 logical CPUs,
CPU-only torch 2.6.0): model init 23.99 s, KB index
9.87 s, retrieval mean 53.98 ms / P95
64.47 ms, end-to-end mean 52.41 ms / P95 62.62 ms (30 repetitions
after 5 warmups on dev queries). With only 36–60 items per cohort, Wilson intervals are wide (e.g. clarification
recall 19.3–68.0% (5/12)); results indicate feasibility, not precise population estimates.


## 13. Ablation Study and Error Analysis

**Retrieval configurations** (frozen test, `ablation.retrieval`): A_word_tfidf (Word TF-IDF only): Top-1 0.9444, Recall@3 1.0000, MRR@3 0.9722, category 0.9722;
B_sentence_embeddings (Sentence embeddings only): Top-1 0.9722, Recall@3 1.0000, MRR@3 0.9815, category 1.0000; diagnostic_character_tfidf (Character TF-IDF diagnostic): Top-1 0.9167, Recall@3 0.9722, MRR@3 0.9444, category 0.9722; C_hybrid_without_typo (Hybrid without typo correction): Top-1 0.9444, Recall@3 1.0000, MRR@3 0.9722, category 0.9722;
D_hybrid_with_typo (Hybrid with typo correction): Top-1 0.9722, Recall@3 1.0000, MRR@3 0.9861, category 1.0000. The hybrid matches dense-only Top-1 with higher MRR@3, typo correction (D vs C)
lifts Top-1 from 0.9444 to 0.9722, and character TF-IDF — weakest alone — adds misspelling robustness.

**OOS guard** (final-test decision ablation): with guard, OOS recall 0.6667,
F1 0.7273; without guard, recall 0.5833, F1
0.6667; answerable coverage and clarification recall are unchanged. On development
rows the same ablation moved OOS recall from 0.5833 to
0.7500 at zero false acceptance — a development-only result that motivated enabling
the guard (D008).

**Error analysis** (`reports/error_analysis.csv`, 35 cases): 21
actual errors and 14 near misses (real borderline cases within
0.05 of a threshold, not invented failures): errors are
9 paraphrase, 7 ambiguous, 4 OOS, 1 direct; near misses are 6 OOS, 3 ambiguous, 3 direct, 1 paraphrase, 1 typo.
Most informative: TEST-O02, TEST-A04, TEST-P11, TEST-A05, TEST-P08. No causes beyond the recorded fields are claimed.


## 14. Limitations, Threats to Validity, and Future Work

**Data and validity.** The knowledge base is entirely synthetic fictional CampusIQ Demo College data across six
curated categories, so institutional coverage is narrow by construction. The frozen test has only 60 queries, so
Wilson intervals are wide and results show feasibility on this distribution, not generalization. The KB is
English-only and single-turn (the chat UI displays history but performs no multi-turn reasoning). Validity threats
include accepted dev/test near-duplicate warnings and the OOS guard's dependence on 40 exemplars.

**System limitations visible in the code.** Retrieval is capped at top-k 3 and queries at 300 characters; weights
and thresholds were calibrated on one development set and are not portable across institutions without
re-calibration. Typo correction can only map to KB vocabulary tokens (Section 7.5), and the character track
intentionally sees uncorrected text. Measured final limits remain visible rather than tuned away: ambiguous
clarification recall 0.4167 with false-answer rate
0.4167; OOS rejection recall 0.6667 with hard-OOS recall
0.5000. CPU-only inference costs ~54 ms mean
retrieval plus a ~24 s one-time model load.

**Future work (not implemented):** larger evaluation sets; per-institution recalibration pipelines; richer ambiguity
handling; multilingual support; broader OOS exemplar coverage; human review of KB additions. None are claimed as
current capabilities.


## 15. Conclusion and References

CampusIQ is a retrieval-only, confidence-aware college helpdesk assistant: answers are copied verbatim from a
validated, hash-frozen JSON knowledge base — never generated — and every query resolves to ANSWER, CLARIFY, or
REJECT through calibrated gates. On the frozen final test it reached retrieval Top-1 0.9722
and Recall@3 1.0000, correct-answer rate
0.7222, OOS rejection recall 0.6667,
macro-F1 0.6182, with 117/117 tests passing on CPU, offline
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

