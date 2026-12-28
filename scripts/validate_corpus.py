"""
Validate Precedent on a real policy corpus.

Usage:
  # Use the bundled sample policy document:
  .venv-mac/bin/python scripts/validate_corpus.py

  # Use your own policy document (plain text):
  .venv-mac/bin/python scripts/validate_corpus.py --doc path/to/policy.txt

  # Provide your own questions (JSON file: list of strings or {"queries": [...]}):
  .venv-mac/bin/python scripts/validate_corpus.py --doc policy.txt --queries questions.json

  # Ingest multiple documents (one per --doc, repeat):
  .venv-mac/bin/python scripts/validate_corpus.py --doc a.txt --doc b.txt

The script ingests the document(s) into a fresh SQLite DB, runs each query
through the full Precedent pipeline, and prints the answer/refusal, confidence,
and a short trace summary. Results are saved to validate_results.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import date, datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from sqlmodel import Session, create_engine as sa_create_engine, SQLModel

from app.core.config import settings
from app.core.database import create_engine_and_tables
from app.core.generation import run_full_pipeline
from app.core.llm_provider import create_llm_provider
from app.core.chunking import chunk_text
from app.models import Document, PolicyChunk

DB_PATH = "validate_precedent.db"
RESULTS_FILE = "validate_results.json"

DEFAULT_SAMPLE_DOC = """EMPLOYEE HANDBOOK — ACME CORP (2024 EDITION)

1. PURPOSE AND SCOPE
This handbook applies to all full-time and part-time employees of Acme Corp
headquartered at the main campus. It does not apply to contractors or interns
unless explicitly stated.

2. WORK HOURS AND ATTENDANCE
Standard working hours are 9:00 AM to 5:30 PM, Monday through Friday.
Employees must record attendance via the time-tracking system. Late arrivals
of more than 15 minutes require supervisor notification.

3. LEAVE POLICY
3.1 Annual Leave: Employees are entitled to 20 days of paid annual leave per
calendar year. Leave must be requested at least 14 days in advance through the
HR portal.
3.2 Sick Leave: Employees receive 10 days of paid sick leave per year. A
medical certificate is required for absences exceeding 3 consecutive days.
3.3 Maternity Leave: Female employees are entitled to 26 weeks of paid
maternity leave. Paternity leave of 2 weeks is available for male employees.

4. REIMBURSEMENT OF BUSINESS EXPENSES
4.1 Eligibility: Employees are eligible for reimbursement of approved business
expenses incurred in the course of duties.
4.2 Receipts: All reimbursement claims require itemized receipts submitted
within 30 days of incurrence. Claims without receipts will not be processed.
4.3 Approval Thresholds: Claims over Rs. 20,000 require pre-approval from the
department head. Claims over Rs. 50,000 require CFO approval.
4.4 Annual Cap: The maximum reimbursement per fiscal year is Rs. 75,000 for
all employee categories. Unused amounts do not carry forward.
4.5 Processing Time: Approved reimbursements are processed within 15 business
days of approval.

5. REMOTE WORK POLICY
5.1 Eligibility: Employees with at least 6 months of tenure may request remote
work arrangements. Approval is at the manager's discretion.
5.2 Schedule: Remote work is limited to 2 days per week. Employees must be
available during core hours (10 AM - 4 PM).
5.3 Equipment: The company provides a laptop and monitor. Home internet costs
are not reimbursed.

6. CODE OF CONDUCT
Employees are expected to maintain professional standards. Harassment,
discrimination, and conflicts of interest are strictly prohibited. Violations
may result in disciplinary action up to and including termination.

7. INFORMATION SECURITY
All employees must use company-approved devices. Sharing credentials is
prohibited. Data classified as confidential must not be stored on personal
devices or cloud services.

8. TRAINING AND DEVELOPMENT
Each employee is allocated Rs. 25,000 per year for professional development.
Training requests require manager approval and must be submitted 30 days in
advance.

9. PERFORMANCE REVIEWS
Annual performance reviews are conducted in March. Mid-year check-ins occur
in September. Ratings are on a 1-5 scale.

10. TERMINATION AND EXIT
Notice period is 60 days for permanent employees and 30 days for probationary
employees. Exit interviews are mandatory.
"""

DEFAULT_QUERIES = [
    "How many days of paid annual leave do employees get?",
    "What is the maximum reimbursement per fiscal year?",
    "When is pre-approval required for reimbursement claims?",
    "What is the company policy on remote work?",
    "How much training budget does each employee get per year?",
    "What is the notice period for permanent employees?",
    "Does the company reimburse home internet costs for remote workers?",
    "What is the dress code for office employees?",
    "How many sick leave days are provided?",
    "What is the maternity leave entitlement?",
]


def populate_db(db_path: str, docs: list) -> None:
    """Populate a fresh DB from a list of (text, metadata) tuples."""
    if os.path.exists(db_path):
        os.remove(db_path)
    url = f"sqlite:///{db_path}"
    engine = sa_create_engine(url, connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        for idx, (text, meta) in enumerate(docs):
            doc_id = meta.get("policy_id", f"doc_{idx}")
            content_hash = __import__("hashlib").sha256(text.encode()).hexdigest()
            doc = Document(
                document_id=doc_id,
                document_name=meta.get("document_name", doc_id),
                content_hash=content_hash,
                ingested_at=datetime.now(timezone.utc),
            )
            session.add(doc)
            session.flush()
            chunks = chunk_text(text, chunk_size=settings.chunk_size, overlap=settings.chunk_overlap)
            for i, ct in enumerate(chunks):
                chunk = PolicyChunk(
                    chunk_id=f"{doc_id}_ch{i}",
                    document_id=doc_id,
                    text=ct,
                    policy_id=meta.get("policy_id", doc_id),
                    version=meta.get("version", "1.0"),
                    status=meta.get("status", "active"),
                    authority_level=meta.get("authority_level", "global"),
                    jurisdiction=meta.get("jurisdiction", "headquarters"),
                    department=meta.get("department", "all"),
                    audience=meta.get("audience", "internal"),
                    effective_from=meta.get("effective_from"),
                    effective_until=meta.get("effective_until"),
                    owner=meta.get("owner", "system"),
                    supersedes=meta.get("supersedes"),
                    superseded_by=meta.get("superseded_by"),
                )
                session.add(chunk)
            session.commit()
    engine.dispose()
    print(f"[DB] Populated {len(docs)} document(s)")


async def run_one(engine, query: str) -> dict:
    provider = create_llm_provider()
    start = time.perf_counter()
    try:
        with Session(engine) as session:
            response, trace = await run_full_pipeline(
                session=session, query=query, k=settings.default_top_k, provider=provider
            )
        elapsed = time.perf_counter() - start
        answer = response.get("answer")
        refusal = response.get("refusal") or {}
        outcome = trace.outcome.value
        answered = outcome == "answered" and answer is not None
        return {
            "query": query,
            "answered": answered,
            "answer": answer or "",
            "refusal_category": (refusal.get("refusal_category") if refusal else None)
            or (trace.refusal_category.value if trace.refusal_category else None),
            "outcome": outcome,
            "confidence": response.get("confidence", trace.final_confidence),
            "latency_s": round(elapsed, 3),
            "claims": trace.claims if answered else [],
            "failures": trace.failures,
            "error": None,
        }
    except Exception as e:
        elapsed = time.perf_counter() - start
        return {
            "query": query,
            "answered": False,
            "answer": "",
            "refusal_category": "provider_error",
            "outcome": "refused_provider_error",
            "confidence": 0.0,
            "latency_s": round(elapsed, 3),
            "claims": [],
            "failures": [],
            "error": str(e),
        }


def load_queries(path: str) -> list:
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):
        return [str(q) for q in data]
    if isinstance(data, dict) and "queries" in data:
        return [str(q) for q in data["queries"]]
    raise ValueError("queries file must be a list of strings or {\"queries\": [...]}")


async def main():
    parser = argparse.ArgumentParser(description="Validate Precedent on a real policy corpus.")
    parser.add_argument("--doc", action="append", default=[], help="Path to a policy text file (repeatable).")
    parser.add_argument("--queries", default=None, help="Path to a JSON file of questions.")
    parser.add_argument("--db", default=DB_PATH, help="SQLite DB path.")
    args = parser.parse_args()

    docs = []
    if args.doc:
        for p in args.doc:
            with open(p, encoding="utf-8") as f:
                text = f.read()
            name = os.path.splitext(os.path.basename(p))[0]
            docs.append((text, {"policy_id": name, "document_name": name}))
    else:
        docs.append((DEFAULT_SAMPLE_DOC, {"policy_id": "acme_handbook_2024", "document_name": "Acme Employee Handbook 2024"}))

    queries = load_queries(args.queries) if args.queries else DEFAULT_QUERIES

    populate_db(args.db, docs)

    engine = create_engine_and_tables(f"sqlite:///{args.db}")
    print(f"Provider: {settings.llm_provider} / model={settings.nvidia_model}")
    print(f"Queries: {len(queries)}\n")

    results = []
    for i, q in enumerate(queries, 1):
        print(f"[{i}/{len(queries)}] {q}")
        r = await run_one(engine, q)
        results.append(r)
        if r["answered"]:
            print(f"  ANSWERED (conf={r['confidence']:.3f}, {r['latency_s']}s): {r['answer'][:300]}")
        else:
            print(f"  REFUSED ({r['outcome']}, {r['latency_s']}s): {r['refusal_category']}")
        if r["failures"]:
            print(f"  failures: {len(r['failures'])}")
        print()

    with open(RESULTS_FILE, "w") as f:
        json.dump({"meta": {"provider": settings.llm_provider, "model": settings.nvidia_model, "n_docs": len(docs), "n_queries": len(queries)}, "results": results}, f, indent=2, default=str)
    print(f"Saved {RESULTS_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
