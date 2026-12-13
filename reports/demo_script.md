# CampusIQ Demonstration Script (3–5 minutes)

> **Fictional demonstration data only.** All institutional policies, contacts, dates, statistics, and facilities are fictional CampusIQ Demo College data.

All demo queries below come from the development set (`data/dev_queries.csv`), never from the frozen final test (`data/test_queries.csv`). Expected actions are the development-set ground truth; live similarity scores are shown by the app but are not quoted here.

## Launch (before the demo)

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:NLTK_DATA = (Resolve-Path .nltk_data).Path
.\.venv\Scripts\streamlit.exe run app.py
```

First load takes ~24 s (model init) + ~10 s (index build) per `reports/latency.json`; open the browser during this time.

## Segment 1 — Introduction and problem statement (~30 s)

- **Actions:** Show the empty Student Helpdesk tab; point at the sidebar (Total FAQs: 60, six categories × 10, active model all-MiniLM-L6-v2 CPU, calibrated thresholds, fictional-data disclaimer).
- **Narration:** "CampusIQ answers student questions only from a validated JSON knowledge base — no LLM at runtime. Every query becomes ANSWER, CLARIFY, or REJECT. Students type noisy questions: typos, shorthand, paraphrases, ambiguous asks, and out-of-scope requests."
- **Expected result:** Sidebar shows 60 FAQs across Admissions, Academics, Placements, Scholarships, Examinations, Campus Facilities; disclaimer visible.

## Segment 2 — Architecture overview (~30 s)

- **Actions:** Do not click anything; optionally open `reports/technical_report.md` Section 4 in an editor.
- **Narration:** "The pipeline is `src/preprocessor.py` (normalize, shorthand, typo correction, three tracks) → `src/retrieval/hybrid_retriever.py` (384-d local embeddings + word TF-IDF (1,2) + character TF-IDF char_wb (3,5), hybrid 0.75/0.15/0.10) → `src/decision/confidence_handler.py` (ordered gates) → the same shared `src/assistant.py` powers UI, CLI, tests, and evaluation."
- **Expected result:** Audience sees the one-backend architecture; no state change in the app.

## Segment 3 — Normal FAQ query (~30 s)

- **Actions:** Click the **Direct** sample button (DEV-D01) or type: `When is the last day to submit the UG admission form?`
- **Narration:** "A direct question retrieves ADM008 and returns the stored answer verbatim."
- **Expected result:** Decision Status `High Confidence (ANSWER)`, green answer block with the deadline answer, "Retrieved from ADM008", and a score breakdown expander showing semantic/word/character/hybrid scores.

## Segment 4 — Typo query (~30 s)

- **Actions:** Click the **Spelling mistake** sample button (DEV-T01) or type: `What is the appliction fee for admission?`
- **Narration:** "The typo corrector (`src/typo_corrector.py`) fixes `appliction → application` using domain vocabulary and Damerau-Levenshtein distance, guarded by NLTK Words/WordNet so real English words and acronyms are never rewritten."
- **Expected result:** Info banner "Typo correction: appliction → application", then ANSWER with the fee FAQ (ADM005).

## Segment 5 — Paraphrased query (~20 s)

- **Actions:** Click the **Heavy paraphrase** sample button (DEV-P02) or type: `Can previous diploma study count toward joining directly in the second year?`
- **Narration:** "Semantic embeddings handle paraphrase even when few literal tokens match."
- **Expected result:** ANSWER retrieving the lateral-entry FAQ (ADM006).

## Segment 6 — Ambiguous query (~30 s)

- **Actions:** Type a development ambiguous query: `Who is eligible?`
- **Narration:** "Two or three intent words with competing categories above the reject threshold trigger CLARIFY instead of guessing."
- **Expected result:** `Needs Clarification (CLARIFY)` with three category suggestion buttons (Admissions / Placements / Scholarships); clicking one re-asks that FAQ's question.

## Segment 7 — Out-of-scope query (~20 s)

- **Actions:** Click the **Out of scope** sample button (DEV-O01) or type: `Book a train ticket to Jaipur.`
- **Narration:** "The OOS guard compares the query against 40 embedded out-of-scope exemplars; below the reject threshold or guarded, the system refuses instead of hallucinating."
- **Expected result:** `Unsupported Query (REJECT)` with the out-of-scope message.

## Segment 8 — Knowledge Base Manager (~40 s)

- **Actions:** Switch to the **Knowledge Base Manager** tab. In the form: Category = `Campus Facilities`; Question = `Where can I report a broken projector in a demo classroom?`; Answer = `Report demo classroom equipment faults through the facilities maintenance portal listed in the CampusIQ Demo Handbook.` (no unregistered numbers, so fact-consistency validation passes); Alternate 1 = `How do I report faulty classroom equipment?`; Alternate 2 = `Who fixes broken projectors on campus?`; Keywords = `projector`, `classroom equipment`, `maintenance`, `fault report`; click **Validate and add FAQ**.
- **Narration:** "`src/kb_loader.py` validates the whole KB, writes atomically with a timestamped backup, returns the new SHA-256, and the app invalidates the cached retriever."
- **Expected result:** Success message "Added FAC011 atomically and invalidated the retrieval cache"; the FAQ appears in the Active FAQs table; sidebar total becomes 61. (Use a scratch KB via `CAMPUSSIQ_KB_PATH` if the frozen KB must stay untouched.)

## Segment 9 — Evaluation Dashboard (~30 s)

- **Actions:** Switch to **Evaluation Dashboard**.
- **Narration:** "All figures come from executed runs in `reports/`: frozen-test metrics, five figures, the retrieval ablation table, and the error-analysis table. The dashboard warns if the current KB hash differs from the evaluated KB hash."
- **Expected result:** Metric cards (Top-1 0.9722, Recall@3 1.0000, MRR@3 0.9861, answer precision 0.8438, coverage 0.7500, clarification recall 0.4167, OOS rejection recall 0.6667, OOS F1 0.7273), evaluated KB SHA-256, figures, ablation table, error analysis.

## Segment 10 — Closing (~20 s)

- **Actions:** Return to Student Helpdesk; optionally run the CLI: `.\.venv\Scripts\python.exe -m src.cli --query "What is the appliction fee for admission?" --show-scores`
- **Narration:** "Same backend in the UI and CLI. 117/117 tests pass; the final test was frozen and run once; every number shown is generated from hash-verified artifacts. All data is fictional CampusIQ Demo College data."
- **Expected result:** CLI prints the same ANSWER with score breakdown and the fictional-data notice.
