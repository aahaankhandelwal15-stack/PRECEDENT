# PRECEDENT

Internal Policy Assurance Engine. Precedent is a retrieval-augmented policy
question-answering service with an audit trail.

It ingests policy documents as versioned, chunked records with authority
metadata. For each question it retrieves relevant chunks, filters them by
jurisdiction, department, authority, status, and effective dates, and then
generates a grounded answer. If the evidence is missing, conflicting, stale, or
too weak, it refuses with a structured reason. Every query produces a trace
record that shows which chunks, claims, confidence inputs, and budget steps
were used.

## Requirements

- Python 3.11 or newer
- A supported LLM provider: `mock` (default, no network), `nvidia`, `openai`,
  or `anthropic`

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
```

Edit `.env` to set your API token and LLM provider. The default provider is
`mock`, which runs without external calls.

Key settings (see `.env.example` for the full list):

| Variable | Default | Purpose |
| --- | --- | --- |
| `API_TOKEN` | `dev-token-123` | Bearer token for protected endpoints |
| `DATABASE_URL` | `sqlite:///./precedent.db` | SQLite database path |
| `LLM_PROVIDER` | `mock` | `mock`, `nvidia`, `openai`, or `anthropic` |
| `LLM_MODEL` | `mock-model` | Model name for the mock provider |
| `NVIDIA_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | empty | Provider key when using a real provider |
| `DEFAULT_TOP_K` | `5` | Default number of chunks to keep |
| `CONFIDENCE_THRESHOLD` | `0.5` | Minimum confidence to answer |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `50` | Text chunking size and overlap |

Real provider keys are read from `NVIDIA_API_KEY`, `OPENAI_API_KEY`, or
`ANTHROPIC_API_KEY`. Keep `.env` out of version control.

## Run the API

```bash
uvicorn app.main:app --reload
```

The service starts at `http://127.0.0.1:8000`. Interactive docs are at
`http://127.0.0.1:8000/docs`.

All endpoints except `GET /` and `GET /health` require the header
`Authorization: Bearer <API_TOKEN>`.

### Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/v1/ingest` | Chunk and store a policy document |
| `POST` | `/api/v1/retrieval/retrieve` | Retrieve and filter chunks without generating an answer |
| `POST` | `/api/v1/retrieval/query` | Run retrieval and generation and return an answer or refusal |
| `GET` | `/api/v1/trace/{trace_id}` | Fetch a stored audit trace |
| `GET` | `/health` | Health check |

Trace records are kept in process memory. They are lost when the server
restarts.

### Examples

Ingest a policy:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/ingest \
  -H "Authorization: Bearer dev-token-123" \
  -H "Content-Type: application/json" \
  -d '{
    "policy_id": "expense_policy",
    "version": "1.0",
    "authority_level": "global",
    "jurisdiction": "headquarters",
    "department": "all",
    "text": "Expense claims require itemized receipts. Claims over 20000 require department head approval. Claims over 50000 require CFO approval."
  }'
```

Ingesting the same text twice is idempotent and returns the existing document.
To supersede an older policy, set `"supersedes": "expense_policy"` on the new
document and use a new `version`.

- A document with `"status": "draft"` never retires the current policy. Ingest the
  same text, `policy_id`, and `version` again with `"status": "active"` to publish it.
- If the new version has a future `effective_from`, the current one stays in force
  until the day before. It is not listed in `superseded`, because it is still active.

Retrieve chunks:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/retrieval/retrieve \
  -H "Authorization: Bearer dev-token-123" \
  -H "Content-Type: application/json" \
  -d '{"query": "When is department head approval required?", "k": 5}'
```

Optional filters: `jurisdiction`, `department`, `authority_level`.

Ask a question:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/retrieval/query \
  -H "Authorization: Bearer dev-token-123" \
  -H "Content-Type: application/json" \
  -d '{"query": "When is department head approval required?", "k": 5, "trace": true}'
```

Optional fields: `jurisdiction`, `department`, `authority_level`. If omitted, a
jurisdiction or "`<name>` department" named in the question is used; otherwise the
defaults are `headquarters` and `all`. The trace records which applied.

An answer is returned only if it rests on verified claims:

- Each claim's whole quote must appear verbatim in a retrieved chunk.
- Every number in a claim must appear in the cited chunk or in the question.
- If only some claims pass, the answer is rebuilt from those and says so.
- If none pass, the query is refused with `low_confidence_generation`.

These checks do not judge meaning: a real quote attached to a claim it does not
support can still pass.

The response contains either `answer` with a confidence score or `refusal`
with a `refusal_category` and reason. Set `"trace": false` to omit the trace
record from the response.

Fetch a trace:

```bash
curl http://127.0.0.1:8000/api/v1/trace/<trace_id> \
  -H "Authorization: Bearer dev-token-123"
```

## Tests

The test suite uses mocks and a controlled synthetic corpus. It makes no
external API calls.

```bash
pytest -q
```

## Validation scripts

These scripts run the full pipeline and write JSON results to the project
root. Set `LLM_PROVIDER` in `.env` first; with `mock` the answer
is just the opening words of the top chunk.

Validate on a sample employee handbook or your own policies:

```bash
python scripts/validate_corpus.py
python scripts/validate_corpus.py --doc path/to/policy.txt --doc path/to/other.txt
python scripts/validate_corpus.py --doc policy.txt --queries questions.json
```

The queries file is a JSON array of strings or an object with a `queries`
array. Each run writes its results to `validate_results.json`.


Validate on the bundled SEBI corpus (`data/sebi_corpus/*.txt`) and golden
questions (`sebi_golden_test.jsonl`):

```bash
python scripts/validate_sebi.py
```

Compare Precedent with naive and prompted RAG baselines:

```bash
python scripts/evaluate.py
```

## Evaluation results

These results were recorded on 2026-12-26 with provider `nvidia` and model
`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`. They come from the revision
before the code simplification and the later reliability fixes. They were not
re-run since, so treat them as a baseline. Run the scripts again to get current numbers.

### SEBI corpus (`scripts/validate_sebi.py`)

10 documents, 25 golden questions.

| Metric | Result |
| --- | --- |
| Outcome match | 25/25 |
| Refusal category match | 24/25 |
| Key facts (strict, all hit) | 9/25 |
| Errors | 0 |
| Schema-repair retries | 9 |
| Latency p50 / p95 | 20.3 s / 50.7 s |
| Confusion matrix | TP=20, TN=5, FP=0, FN=0 |

All 5 questions that should refuse were refused. No question that should be
answered was refused.

### Controlled corpus (`scripts/evaluate.py`)

15 golden questions: 9 answerable and 6 refuse-worthy. Precedent ran 3 times;
naive RAG and prompted RAG ran once.

| Metric | Precedent | Naive RAG | Prompted RAG |
| --- | --- | --- | --- |
| Answerable accuracy | 8/9 | 8/9 | 8/9 |
| Hallucination rate | 0/6 | 4/6 | 1/6 |
| False abstention rate | 0/9 | 0/9 | 0/9 |
| Authority/conflict recall (planted cases) | 4/4 | 0/4 | 0/4 |
| Cited claims verified | 11/11 | n/a | n/a |
| Decision stability (3 repeats) | 15/15 | n/a | n/a |
| Latency p50 / p95 | 5.4 s / 40.1 s | 3.3 s / 15.6 s | 3.5 s / 21.8 s |

Precedent had an AUROC of 1.0 between confidence scores for answerable and
refuse-worthy questions. It answered with at least one claim in all 9 answered
replies, and all claims were verified in all 9 replies.

### Sample handbook (`scripts/validate_corpus.py`)

10 questions on the built-in ACME handbook. 8 were answered and 2 were
refused (one `validation_error`, one `no_evidence`). This script has no
ground-truth labels, so it has no accuracy score.

Result files (`sebi_validate_results.json`, `eval_results.json`,
`validate_results.json`) are written to the project root and are not committed.

## Project layout

```
app/
  main.py                  FastAPI app, health and root endpoints
  models.py                Document and PolicyChunk database tables
  schemas.py               Request, response, and trace schemas
  api/v1/endpoints/        ingest, retrieval, and trace routes
  core/
    config.py              Environment settings
    database.py            Database engine and session helpers
    chunking.py            Text chunking
    retrieval.py           Decomposition, BM25 retrieval, authority filtering,
                           conflict detection, sufficiency scoring
    generation_prompts.py  Prompt construction and response parsing
    generation.py          Generation, claim verification, full pipeline
    confidence_scorer.py   Confidence score and refusal decision
    llm_provider.py        Mock, NVIDIA, OpenAI, and Anthropic providers
    budget.py              Execution budget limits
    timeouter.py           Wall-clock timeout guard
    numeric.py             Number matching between answers and sources
    validation.py          Structured output validation
    errors.py              Error types and error mapping
scripts/                   Validation and evaluation scripts
tests/test_suite.py        Failure-mode test suite
tests/test_reliability.py  End-to-end tests of the API with scripted LLM output
data/sebi_corpus/          SEBI policy text files
sebi_golden_test.jsonl     SEBI validation questions
```
