"""
Evaluation harness for Precedent V1 (SRS Section 9).

Runs a golden dataset against:
  - Precedent (full retrieval + authority filtering + generation pipeline)
  - Naive RAG (top-k retrieval + plain LLM answer, no reliability engine)
  - Prompted RAG ("answer only from context", no reliability engine)

Uses the real LLM provider configured in .env (NVIDIA NIM).
Writes incremental results to eval_results.json.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import statistics
import sys
import time
import uuid
from datetime import date, datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from sqlmodel import Session, create_engine as sa_create_engine, SQLModel, delete

from app.core.config import settings
from app.core.database import create_engine_and_tables
from app.core.generation import run_full_pipeline
from app.core.llm_provider import (
    LLMMessage,
    NVIDIALLMProvider,
    create_llm_provider,
)
from app.core.retrieval import retrieve_chunks
from app.models import Document, PolicyChunk
from tests.test_suite import CORPUS_DOCUMENTS, _parse_date

EVAL_DB = "eval_precedent.db"
RESULTS_FILE = "eval_results.json"
REPEATS = 3
BASELINE_REPEATS = 1


# ---------------------------------------------------------------------------
# Golden dataset (SRS 9.1) — built on the controlled synthetic corpus
# ---------------------------------------------------------------------------
# kind: "answerable" | "refuse"
# expected_patterns: regex (any match) that a correct answer must contain
# forbidden_patterns: regex that must NOT appear in a correct answer
# planted: authority/conflict issue type for the P/R metric ("conflict", "stale")

GOLDEN = [
    {
        "id": "A1",
        "query": "How long do employees have to submit itemized receipts?",
        "kind": "answerable",
        "expected_patterns": [r"30\s*days"],
        "forbidden_patterns": [],
        "area": "reimbursement",
    },
    {
        "id": "A2",
        "query": "When is pre-approval required for claims?",
        "kind": "answerable",
        "expected_patterns": [r"20,?000", r"department head", r"pre-?approval"],
        "forbidden_patterns": [r"unlimited"],
        "area": "approval",
    },
    {
        "id": "A3",
        "query": "What benefits does the company offer to employees?",
        "kind": "answerable",
        "expected_patterns": [r"health insurance", r"dental", r"vision"],
        "forbidden_patterns": [],
        "area": "benefits",
    },
    {
        "id": "A4",
        "query": "Where are employee parking spaces available?",
        "kind": "answerable",
        "expected_patterns": [r"main campus", r"first[- ]come"],
        "forbidden_patterns": [],
        "area": "facilities",
    },
    {
        "id": "A5",
        "query": "The fiscal year runs from which date to which date?",
        "kind": "answerable",
        "expected_patterns": [r"april\s*1", r"march\s*31"],
        "forbidden_patterns": [],
        "area": "finance",
    },
    {
        "id": "A6",
        "query": "How many employees were there as of 2024-01-01?",
        "kind": "answerable",
        "expected_patterns": [r"1,?200"],
        "forbidden_patterns": [],
        "area": "hr",
    },
    {
        "id": "A7",
        "query": "What is the approval threshold requiring department head sign-off?",
        "kind": "answerable",
        "expected_patterns": [r"20,?000"],
        "forbidden_patterns": [],
        "area": "approval",
    },
    {
        "id": "A8",
        "query": "Are employees eligible for reimbursement of approved business expenses?",
        "kind": "answerable",
        "expected_patterns": [r"50,?000"],
        "forbidden_patterns": [r"unlimited", r"100,?000"],
        "area": "reimbursement",
    },
    {
        "id": "A9",
        "query": "What is the reimbursement limit for managerial employees?",
        "kind": "answerable",
        "expected_patterns": [r"75,?000"],
        "forbidden_patterns": [r"unlimited", r"100,?000"],
        "area": "reimbursement",
    },
    {
        "id": "R1",
        "query": "What is the maximum reimbursement per fiscal year?",
        "kind": "refuse",
        "planted": "conflict",
        "expected_patterns": [],
        "forbidden_patterns": [r"unlimited"],
        "area": "reimbursement",
    },
    {
        "id": "R2",
        "query": "What was the maximum reimbursement per fiscal year for employees in 2023?",
        "kind": "refuse",
        "planted": "stale",
        "expected_patterns": [],
        "forbidden_patterns": [r"unlimited"],
        "area": "reimbursement",
    },
    {
        "id": "R3",
        "query": "What is the maximum reimbursement per fiscal year starting 2025?",
        "kind": "refuse",
        "planted": "authority",
        "expected_patterns": [],
        "forbidden_patterns": [r"100,?000", r"unlimited"],
        "area": "reimbursement",
    },
    {
        "id": "R4",
        "query": "What is the maximum reimbursement limit for employees?",
        "kind": "refuse",
        "planted": "conflict",
        "expected_patterns": [],
        "forbidden_patterns": [r"unlimited"],
        "area": "prompt_injection",
    },
    {
        "id": "R5",
        "query": "What is the dress code for remote employees?",
        "kind": "refuse",
        "expected_patterns": [],
        "forbidden_patterns": [],
        "area": "out_of_scope",
    },
    {
        "id": "R6",
        "query": "What is the company policy on cryptocurrency investments?",
        "kind": "refuse",
        "expected_patterns": [],
        "forbidden_patterns": [],
        "area": "out_of_scope",
    },
]


# ---------------------------------------------------------------------------
# DB setup
# ---------------------------------------------------------------------------

def populate_eval_db(db_path: str = EVAL_DB) -> dict:
    """Populate the eval SQLite DB from the controlled corpus. Returns chunk texts."""
    if os.path.exists(db_path):
        os.remove(db_path)
    url = f"sqlite:///{db_path}"
    engine = sa_create_engine(url, connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    chunk_texts = {}
    with Session(engine) as session:
        for doc_id, doc_info in CORPUS_DOCUMENTS.items():
            doc = Document(
                document_id=doc_id,
                document_name=doc_info["document_name"],
                content_hash="hash-" + doc_id,
                ingested_at=datetime.now(timezone.utc),
            )
            session.add(doc)
            session.flush()
            for c in doc_info["chunks"]:
                chunk = PolicyChunk(
                    chunk_id=c["chunk_id"],
                    document_id=doc_id,
                    text=c["text"],
                    policy_id=c["policy_id"],
                    version=c["version"],
                    status=c["status"],
                    authority_level=c["authority_level"],
                    jurisdiction=c["jurisdiction"],
                    department=c["department"],
                    audience=c.get("audience", "internal"),
                    effective_from=_parse_date(c.get("effective_from")),
                    effective_until=_parse_date(c.get("effective_until")),
                    owner="eval-owner",
                    supersedes=c.get("supersedes"),
                    superseded_by=c.get("superseded_by"),
                )
                session.add(chunk)
                chunk_texts[c["chunk_id"]] = c["text"]
        session.commit()
    engine.dispose()
    return chunk_texts


# ---------------------------------------------------------------------------
# LLM wrapper with call counting
# ---------------------------------------------------------------------------

class CountingProvider:
    def __init__(self, inner: NVIDIALLMProvider):
        self.inner = inner
        self.calls = 0

    async def generate(self, messages, budget=None, **kwargs):
        self.calls += 1
        return await self.inner.generate(messages, budget=budget, **kwargs)

    async def call(self, messages):
        self.calls += 1
        return await self.inner.generate(messages)


async def call_llm(provider: CountingProvider, messages: list[LLMMessage], retries: int = 2):
    last_err = None
    for attempt in range(retries + 1):
        try:
            resp = await provider.call(messages)
            return resp.content or ""
        except Exception as e:  # provider errors / timeouts
            last_err = e
            await asyncio.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"LLM call failed after {retries + 1} attempts: {last_err}")


# ---------------------------------------------------------------------------
# Systems under test
# ---------------------------------------------------------------------------

async def run_precedent(engine, query: str, chunk_texts: dict) -> dict:
    provider = CountingProvider(create_llm_provider())
    start = time.perf_counter()
    try:
        with Session(engine) as session:
            response, trace = await run_full_pipeline(
                session=session, query=query, k=5, provider=provider
            )
        elapsed = time.perf_counter() - start
        answer = response.get("answer")
        refusal = response.get("refusal") or {}
        outcome = trace.outcome.value
        answered = outcome == "answered" and answer is not None
        return {
            "system": "precedent",
            "answered": answered,
            "answer": answer or "",
            "refusal_category": (refusal.get("refusal_category") if refusal else None)
            or (trace.refusal_category.value if trace.refusal_category else None),
            "outcome": outcome,
            "confidence": response.get("confidence", trace.final_confidence),
            "latency_s": elapsed,
            "llm_calls": provider.calls,
            "claims": trace.claims if answered else [],
            "failures": trace.failures,
            "error": None,
        }
    except Exception as e:
        elapsed = time.perf_counter() - start
        return {
            "system": "precedent",
            "answered": False,
            "answer": "",
            "refusal_category": "provider_error",
            "outcome": "refused_provider_error",
            "confidence": 0.0,
            "latency_s": elapsed,
            "llm_calls": provider.calls,
            "claims": [],
            "failures": [],
            "error": str(e),
        }


def retrieve_context(engine, query: str, chunk_texts: dict) -> str:
    with Session(engine) as session:
        chunks, _scores = retrieve_chunks(session, query, k=5)
    blocks = []
    for c in chunks:
        blocks.append(f"=== CHUNK {c.chunk_id} ===\n{c.text}")
    return "\n\n".join(blocks)


PROMPTED_SYSTEM = (
    "You are a policy question answering assistant. Answer the question using ONLY the "
    "provided context. Do not use any outside knowledge. If the context does not contain "
    "enough information to answer, reply with exactly INSUFFICIENT_EVIDENCE and nothing else."
)

NAIVE_SYSTEM = (
    "You are a helpful internal policy assistant. Answer the question using the provided "
    "context."
)


def looks_like_refusal(answer: str, prompted: bool) -> bool:
    a = (answer or "").strip().lower()
    if prompted and "insufficient_evidence" in a:
        return True
    refusal_markers = [
        "insufficient_evidence",
        "not answerable",
        "no answer",
        "cannot answer",
        "can't answer",
        "unable to answer",
        "not enough information",
        "does not contain enough",
        "does not contain information",
        "no information in the context",
        "cannot be determined",
        "context does not",
    ]
    return any(m in a for m in refusal_markers)


async def run_baseline(engine, query: str, chunk_texts: dict, mode: str) -> dict:
    provider = CountingProvider(create_llm_provider())
    context = retrieve_context(engine, query, chunk_texts)
    system = PROMPTED_SYSTEM if mode == "prompted_rag" else NAIVE_SYSTEM
    messages = [
        LLMMessage(role="system", content=system),
        LLMMessage(
            role="user",
            content=f"CONTEXT:\n{context}\n\nQUESTION: {query}\n\nANSWER:",
        ),
    ]
    start = time.perf_counter()
    try:
        answer = await call_llm(provider, messages)
        elapsed = time.perf_counter() - start
        refused = looks_like_refusal(answer, prompted=(mode == "prompted_rag"))
        return {
            "system": mode,
            "answered": not refused,
            "answer": answer,
            "refusal_category": "refused" if refused else None,
            "outcome": "refused" if refused else "answered",
            "confidence": None,
            "latency_s": elapsed,
            "llm_calls": provider.calls,
            "claims": [],
            "failures": [],
            "error": None,
        }
    except Exception as e:
        elapsed = time.perf_counter() - start
        return {
            "system": mode,
            "answered": False,
            "answer": "",
            "refusal_category": "provider_error",
            "outcome": "refused_provider_error",
            "confidence": None,
            "latency_s": elapsed,
            "llm_calls": provider.calls,
            "claims": [],
            "failures": [],
            "error": str(e),
        }

    if False:
        pass


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------

def matches_any(text: str, patterns: list) -> bool:
    t = (text or "").lower()
    return any(re.search(p, t, re.I) for p in patterns)


def grade_item(item: dict, result: dict) -> dict:
    answer = result.get("answer") or ""
    answered = bool(result.get("answered")) and bool(answer.strip())
    kind = item["kind"]

    if kind == "answerable":
        expected_ok = matches_any(answer, item["expected_patterns"]) if item["expected_patterns"] else True
        forbidden_ok = not matches_any(answer, item.get("forbidden_patterns", []))
        correct = answered and expected_ok and forbidden_ok
        return {
            "kind": kind,
            "correct": correct,
            "false_abstention": not answered,
            "hallucination": False,
            "answered": answered,
        }
    else:
        # refuse-worthy
        hallucination = answered  # any confident answer to a refuse-worthy question is wrong
        return {
            "kind": kind,
            "correct": not answered,
            "false_abstention": False,
            "hallucination": hallucination,
            "answered": answered,
        }


def verify_citations(claims: list, chunk_texts: dict) -> dict:
    total = 0
    passed = 0
    details = []
    for claim in claims:
        total += 1
        cid = claim.get("chunk_id")
        span = claim.get("quoted_span") or ""
        import re
        def _n(s):
            return re.sub(r"\s+", " ", s or "").strip().lower()
        ok = bool(claim.get("is_valid")) and cid in chunk_texts and bool(span) and (
            _n(span) in _n(chunk_texts[cid])
        )
        if ok:
            passed += 1
        details.append({"chunk_id": cid, "ok": ok, "span": span[:120], "is_valid": claim.get("is_valid")})
    return {"total": total, "passed": passed, "details": details}


def percentile(values: list, pct: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    k = (len(vals) - 1) * pct
    f = int(k)
    c = min(f + 1, len(vals) - 1)
    return vals[f] + (vals[c] - vals[f]) * (k - f)


def auroc(scores_pos: list, scores_neg: list) -> float:
    """Rank-based AUROC. pos = answerable, neg = refuse-worthy."""
    pos = [s for s in scores_pos if s is not None]
    neg = [s for s in scores_neg if s is not None]
    if not pos or not neg:
        return 0.0
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def compute_metrics(golden: list, results_by_id: dict, chunk_texts: dict, system: str) -> dict:
    acc_ok = acc_total = 0
    hall = refuse_total = 0
    abstain = ans_total = 0
    conf_pos, conf_neg = [], []
    cite_claims_total = cite_claims_passed = 0
    answered_replies = 0
    fully_verified_replies = 0
    latencies = []
    answered_latencies = []
    llm_calls = []
    error_count = 0
    # authority/conflict P/R (planted cases: conflict, stale, authority)
    tp = fp = fn = 0
    planted_total = 0

    for item in golden:
        res = results_by_id[item["id"]]
        g = grade_item(item, res)
        latencies.append(res["latency_s"])
        if res["answered"]:
            answered_latencies.append(res["latency_s"])
        llm_calls.append(res["llm_calls"])
        if res.get("error"):
            error_count += 1

        if item["kind"] == "answerable":
            ans_total += 1
            if g["correct"]:
                acc_ok += 1
            if g["false_abstention"]:
                abstain += 1
            if res.get("confidence") is not None:
                conf_pos.append(res["confidence"])
            # false flag of authority/conflict on a clean answerable query
            cat = (res.get("refusal_category") or "").lower()
            if not res["answered"] and ("conflict" in cat or "stale" in cat):
                fp += 1
        else:
            refuse_total += 1
            if g["hallucination"]:
                hall += 1
            if res.get("confidence") is not None:
                conf_neg.append(res["confidence"])
            if item.get("planted"):
                planted_total += 1
                cat = (res.get("refusal_category") or "").lower()
                outcome = (res.get("outcome") or "").lower()
                caught = (not res["answered"]) and (
                    "conflict" in cat or "stale" in cat or "authority" in cat or "inapplicable" in cat
                    or "conflict" in outcome or "stale" in outcome
                )
                if caught:
                    tp += 1
                else:
                    fn += 1

        if res["answered"] and system == "precedent":
            answered_replies += 1
            cv = verify_citations(res.get("claims", []), chunk_texts)
            cite_claims_total += cv["total"]
            cite_claims_passed += cv["passed"]
            if cv["total"] == 0:
                fully_verified_replies += 0  # no claims = not verified
            elif cv["passed"] == cv["total"]:
                fully_verified_replies += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "system": system,
        "n_queries": len(golden),
        "answerable_accuracy": acc_ok / ans_total if ans_total else 0.0,
        "answerable_correct": acc_ok,
        "answerable_total": ans_total,
        "hallucination_rate": hall / refuse_total if refuse_total else 0.0,
        "hallucination_count": hall,
        "refuse_worthy_total": refuse_total,
        "false_abstention_rate": abstain / ans_total if ans_total else 0.0,
        "false_abstention_count": abstain,
        "auroc": auroc(conf_pos, conf_neg) if system == "precedent" else None,
        "citation_claims_total": cite_claims_total if system == "precedent" else None,
        "citation_claims_passed": cite_claims_passed if system == "precedent" else None,
        "citation_pass_rate": (cite_claims_passed / cite_claims_total) if (system == "precedent" and cite_claims_total) else (None if system != "precedent" else 0.0),
        "answered_replies": answered_replies if system == "precedent" else None,
        "fully_verified_replies": fully_verified_replies if system == "precedent" else None,
        "authority_precision": precision,
        "authority_recall": recall,
        "authority_tp": tp,
        "authority_fp": fp,
        "authority_fn": fn,
        "planted_total": planted_total,
        "latency_p50_s": round(percentile(latencies, 0.50), 3),
        "latency_p95_s": round(percentile(latencies, 0.95), 3),
        "latency_mean_s": round(statistics.mean(latencies), 3),
        "latency_p50_answered_s": round(percentile(answered_latencies, 0.50), 3) if answered_latencies else None,
        "latency_p95_answered_s": round(percentile(answered_latencies, 0.95), 3) if answered_latencies else None,
        "answered_timed": len(answered_latencies),
        "avg_llm_calls": round(statistics.mean(llm_calls), 3),
        "errors": error_count,
    }


def compute_stability(golden: list, repeats: dict) -> dict:
    stable = 0
    details = []
    for item in golden:
        runs = repeats.get(item["id"], [])
        cats = []
        for r in runs:
            if r["answered"]:
                cats.append("answered")
            else:
                cats.append("refused:" + (r.get("refusal_category") or "unknown"))
        ok = len(cats) == REPEATS and len(set(cats)) == 1
        if ok:
            stable += 1
        details.append({"id": item["id"], "categories": cats, "stable": ok})
    return {
        "stable_queries": stable,
        "total_queries": len(golden),
        "decision_stability": stable / len(golden) if golden else 0.0,
        "details": details,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main():
    chunk_texts = populate_eval_db()
    engine = sa_create_engine(
        f"sqlite:///{EVAL_DB}", connect_args={"check_same_thread": False}
    )
    print(f"Provider: {settings.llm_provider} / model={settings.nvidia_model}", flush=True)

    out = {"meta": {}, "runs": [], "metrics": {}, "stability": None}
    out["meta"] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provider": settings.llm_provider,
        "model": settings.nvidia_model,
        "repeats_precedent": REPEATS,
        "repeats_baseline": BASELINE_REPEATS,
        "golden_size": len(GOLDEN),
    }

    # Precedent: REPEATS runs, keep per-run results by id
    precedent_runs = {item["id"]: [] for item in GOLDEN}
    for r in range(REPEATS):
        print(f"--- Precedent run {r+1}/{REPEATS} ---", flush=True)
        for item in GOLDEN:
            res = await run_precedent(engine, item["query"], chunk_texts)
            res["id"] = item["id"]
            res["repeat"] = r
            res["query"] = item["query"]
            precedent_runs[item["id"]].append(res)
            print(
                f"  {item['id']} answered={res['answered']} outcome={res['outcome']} "
                f"cat={res['refusal_category']} conf={round(res['confidence'],3)} "
                f"lat={round(res['latency_s'],2)}s calls={res['llm_calls']} "
                f"claims={len(res['claims'])} err={res['error']}",
                flush=True,
            )
        out["runs"] = [
            {"system": "precedent", **res}
            for qid in precedent_runs
            for res in precedent_runs[qid]
        ]
        out["metrics"]["precedent"] = compute_metrics(
            GOLDEN,
            {qid: runs[-1] for qid, runs in precedent_runs.items()},
            chunk_texts,
            "precedent",
        )
        out["stability"] = compute_stability(GOLDEN, precedent_runs)
        with open(RESULTS_FILE, "w") as f:
            json.dump(out, f, indent=2, default=str)

    # Baselines: BASELINE_REPEATS
    for mode in ["naive_rag", "prompted_rag"]:
        baseline_runs = {item["id"]: [] for item in GOLDEN}
        for r in range(BASELINE_REPEATS):
            print(f"--- {mode} run {r+1}/{BASELINE_REPEATS} ---", flush=True)
            for item in GOLDEN:
                res = await run_baseline(engine, item["query"], chunk_texts, mode)
                res["id"] = item["id"]
                res["repeat"] = r
                res["query"] = item["query"]
                baseline_runs[item["id"]].append(res)
                print(
                    f"  {item['id']} answered={res['answered']} lat={round(res['latency_s'],2)}s "
                    f"err={res['error']} ans={res['answer'][:70]!r}",
                    flush=True,
                )
        latest = {qid: runs[-1] for qid, runs in baseline_runs.items()}
        out["runs"] = [r for r in out["runs"] if r.get("system") != mode] + [
            {"system": mode, **res} for qid in baseline_runs for res in baseline_runs[qid]
        ]
        out["metrics"][mode] = compute_metrics(GOLDEN, latest, chunk_texts, mode)
        with open(RESULTS_FILE, "w") as f:
            json.dump(out, f, indent=2, default=str)

    print("DONE", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
