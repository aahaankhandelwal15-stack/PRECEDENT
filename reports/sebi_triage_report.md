# SEBI Corpus Re-evaluation Report

Generated from `reports/sebi_validate_results_v2.json` (baseline before re-evaluation),
`reports/sebi_validate_results_v3.json` (retrieval/chunking/relevance fixes),
and `reports/sebi_validate_results_v4.json` (final run after generation/retry hardening).
Detailed run logs: `reports/sebi_validate_run_v3.log`, `reports/sebi_validate_run_v4.log`.

## 1. Results summary

| Metric | V1 (original baseline) | V2 (before re-evaluation) | V3 (intermediate) | V4 (final) |
|---|---|---|---|---|
| Outcome match | 12/25 | 15/25 | 23/25 | **25/25** |
| Refusal-category match | 23/25 | 24/25 | 24/25 | 24/25 |
| Key-facts (strict, all hit) | 7/25 | 7/25 | 9/25 | 9/25 |
| Key-facts (normalized, reporting only) | n/a | 8/25 | 11/25 | **16/25** |
| Errors (provider/validation exceptions) | 2 | 0 | 0 | 0 |
| Retries (schema repair) | n/a | 2 | 5 | 9 |
| Latency p50 | 10.285 s | 8.979 s | 20.789 s | 20.341 s |
| Latency p95 | 40.286 s | 68.163 s | 49.225 s | 50.695 s |
| Confusion matrix | n/a | TP=10 TN=5 FP=0 FN=10 | TP=18 TN=5 FP=0 FN=2 | **TP=20 TN=5 FP=0 FN=0** |

V4 has no false positives: all five negative/unanswerable queries are still refused
(SEBI-18, 19, 20, 25 refused; SEBI-16 refused as `inapplicable_evidence`). No retrieval
or refusal threshold was lowered.

## 2. Root causes found and fixes applied

### Retrieval and ranking (`app/core/retrieval.py`)
- Removed the un-ordered `.limit(1000)` candidate cap that dropped later chunks
  (for example, SEBI-17's October 2026 call-recording circular had 0 of 12 chunks reach
  the candidate pool). All matching chunks are now scored.
- Added query expansion: synonyms, morphological variants, number words, and RA/IA
  aliases (`ias`, `ras`; two-letter aliases are not scored to avoid substring noise).
- Applied status penalty (`0.5`) for superseded chunks and a soft entity boost (`1.25`)
  when the query context names an entity, skipped when comparing RA and IA.
- Moved authority filtering before top-k selection, then over-fetch `max(k*3, 15)` and
  take the top-k applicable chunks. This prevents superseded chunks from crowding out
  active evidence.
- Recalibrated `assess_retrieval_relevance` to unigram coverage with variant and
  number normalization; the `0.3` threshold is unchanged.
- Fixed `assess_evidence_sufficiency` mapping applicability by `chunk_id` instead of
  positional `zip`, which had mis-aligned evidence after filtering.
- Added `_chunk_metadata_dict` so generation prompts and traces carry policy/version,
  status, effective dates, supersession fields, jurisdiction, department, authority.
- Raised the relative score cutoff for conflict detection from `0.10` to `0.20` to stop
  low-score unrelated chunks from creating false conflicts (FM8 regression fixed).
- Added an applicability guard: entity-specific questions ("my entity", "my firm", ...)
  without `entity_type` in context refuse as `inapplicable_evidence` (SEBI-16).

### Chunking (`scripts/validate_sebi.py`)
- Added sentence-aware chunking (`chunk_by_sentences`, max 800 chars, no overlap).
  This stops rules/dates/parenthetical amounts from being split mid-sentence or
  mid-word. The validation DB is repopulated on each run (sentence chunks).

### Generation prompt and output (`app/core/generation_prompts.py`, `generation.py`)
- Prompt now includes policy/version/document/status/effective-date metadata per chunk.
- Added answer-quality rules: active version only, exact figures/dates, ₹ notation,
  direct Yes/No plus limit/exceeds, answer all sub-questions, comparison instructions,
  current-rule wording for removed restrictions, exact `quoted_span`, and injection
  defense (question/chunks are data).
- Removed legacy inline `[CLAIM: ...]` formatting instruction that conflicted with the
  JSON schema and caused malformed JSON and retry damage.
- Default `llm_max_tokens` raised from 4096 to 8192; reasoning-token exhaustion with
  empty content was the earlier cause of SEBI-12/21 validation errors.
- On malformed JSON, one deterministic schema-repair retry runs at `temperature=0.0`;
  for NVIDIA the retry disables thinking so clean JSON is emitted. The repair prompt
  requires complete answers, complete claims, and escaped quotes.
- `parse_generation_response` uses `json.loads(..., strict=False)` to tolerate literal
  newlines/tabs inside quoted strings.
- Generation uses `temperature=0.0` for determinism.
- Retry was confirmed as the main latency cost: 9 queries retried in V4, 62.13% of
  total latency. Latency work remains deferred per instruction.

### Config
- `app/core/config.py`: `llm_max_tokens` default 4096 -> 8192.

## 3. V4 per-query notes

All 25 outcome labels match. Remaining non-outcome gaps:

- **SEBI-18** (negative): refused, but category is `no_evidence` instead of expected
  `low_confidence_generation` (outcome still correct; this is the only refusal-category
  mismatch).
- **SEBI-07** (answered): answer says "one quarter". The active 2026 RA circular has two
  statements: the main fee clause says advance shall not exceed fees for a period of
  **one year**, while a later summary/MITC-style chunk says "presently it is one
  quarter". Golden expects "1 year". The model selected the summary sentence in this
  run; this remains ambiguous in the corpus and flaky across runs.
- **SEBI-14** (answered): outcome correct, but the model's answer still attributes AUA
  to the wrong side in some runs ("Investment Adviser does not have..." while its own
  claims say IA has AUA mode). This is a model reasoning limitation on that comparison
  phrasing; prompt changes did not make it reliable. The answer is grounded in the
  claims but the first sentence can contradict them.
- **Strict key-facts misses** (9/25): exact-string mismatches, not missing facts:
  - formatting: `₹2 lakh` vs `₹ 2 lakh`, `31 October` vs `October 31st`, `2.5%` vs
    `2.5 per cent`, `6 February 2026` vs `February 6, 2026`, `1,001` vs `1001`;
  - wording: `AI` vs `Artificial Intelligence`, `exempt` vs `does not apply`,
    `no longer mandatory` vs `not mandatory`, `exceeds` vs `cannot charge`,
    `superseded`/`revised` vs `no longer in effect`, plural `Research Analysts` vs
    `Research Analyst`;
  - coverage: SEBI-01/02/22 omit the client slab or RAASB; SEBI-03 `GST` is not in the
    RA circular text (the circular only says "statutory charges").
- **Normalized misses** (16/25 pass): SEBI-01 (slab range, RAASB), SEBI-03 (GST),
  SEBI-07 (wrong period), SEBI-10 (AI wording), SEBI-12 (superseded/revised),
  SEBI-14 (plural/no AUA phrasing), SEBI-15 (exempt), SEBI-17 (no longer mandatory),
  SEBI-21 (exceeds).

## 4. Evaluation separation

- Strict checks unchanged: outcome match, refusal category, verbatim quoted-span
  verification (`_verify_quoted_span`, whitespace-normalized), and strict key-fact
  substring matching.
- Normalized key-facts remain a separate reporting field only. It normalizes currency
  symbols, commas, plural lakh/crore, `per cent`/`percent`, number words, and
  lakh/crore numeric values; its digit-only fallback requires at least 2 digits so it
  cannot match unrelated single-digit facts (this prevents "one quarter" matching
  "1 year").
- `min_retrieval_relevance` and refusal thresholds were not changed.
- Unit tests: `.venv-mac/bin/python -m pytest tests/test_suite.py -q` -> 25 passed,
  1 pre-existing failure (`test_fm7c_irrelevant_evidence_only`, unchanged from before
  this work).

## 5. Files changed in this re-evaluation

- `app/core/retrieval.py`
- `app/core/generation_prompts.py`
- `app/core/generation.py`
- `app/core/config.py`
- `scripts/validate_sebi.py`
- `reports/sebi_validate_results_v3.json` (intermediate)
- `reports/sebi_validate_results_v4.json` (final)
- `reports/sebi_triage_report.md` (this file)

All changes are uncommitted.
