"""Validate Precedent on the SEBI golden test set.

Usage:
  .venv-mac/bin/python scripts/validate_sebi.py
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
from app.core.chunking import chunk_by_sentences
from app.models import Document, PolicyChunk

DB_PATH = "sebi_precedent.db"
RESULTS_FILE = "sebi_validate_results.json"
CORPUS_DIR = "data/sebi_corpus"
GOLDEN_FILE = "sebi_golden_test.jsonl"

# Metadata per document: policy_id, version, status, effective dates, supersession.
DOC_META = {
    "ra_master_circular_2026_02_06": {
        "policy_id": "ra_master_circular", "version": "2026-02-06", "status": "active",
        "effective_from": date(2026, 2, 6), "effective_until": None,
        "supersedes": "2025-06-27", "superseded_by": None,
        "document_name": "SEBI Master Circular for Research Analysts (Feb 06, 2026)",
    },
    "ra_master_circular_2025_06_27": {
        "policy_id": "ra_master_circular", "version": "2025-06-27", "status": "superseded",
        "effective_from": date(2025, 6, 27), "effective_until": date(2026, 2, 5),
        "supersedes": None, "superseded_by": "2026-02-06",
        "document_name": "SEBI Master Circular for Research Analysts (Jun 27, 2025, superseded)",
    },
    "ia_master_circular_2026_02_06": {
        "policy_id": "ia_master_circular", "version": "2026-02-06", "status": "active",
        "effective_from": date(2026, 2, 6), "effective_until": None,
        "supersedes": "2025-06-27", "superseded_by": None,
        "document_name": "SEBI Master Circular for Investment Advisers (Feb 06, 2026)",
    },
    "ia_master_circular_2025_06_27": {
        "policy_id": "ia_master_circular", "version": "2025-06-27", "status": "superseded",
        "effective_from": date(2025, 6, 27), "effective_until": date(2026, 2, 5),
        "supersedes": None, "superseded_by": "2026-02-06",
        "document_name": "SEBI Master Circular for Investment Advisers (Jun 27, 2025, superseded)",
    },
    "stockbrokers_master_circular_2025_06_17": {
        "policy_id": "stockbrokers_master_circular", "version": "2025-06-17", "status": "active",
        "effective_from": date(2025, 6, 17), "effective_until": None,
        "supersedes": None, "superseded_by": None,
        "document_name": "SEBI Master Circular for Stock Brokers (Jun 17, 2025)",
    },
    "ra_call_recording_circular_2026_10_23": {
        "policy_id": "ra_call_recording_circular", "version": "2026-10-23", "status": "active",
        "effective_from": date(2026, 10, 23), "effective_until": None,
        "supersedes": None, "superseded_by": None,
        "document_name": "SEBI Circular RA call recordings institutional (Oct 23, 2026)",
    },
    "ra_audit_circular_2026_03_25": {
        "policy_id": "ra_audit_circular", "version": "2026-03-25", "status": "active",
        "effective_from": date(2026, 3, 25), "effective_until": None,
        "supersedes": None, "superseded_by": None,
        "document_name": "SEBI Circular RA annual audit deadline (Mar 25, 2026)",
    },
    "ra_regulations_2014_amended_2026_10": {
        "policy_id": "ra_regulations_2014", "version": "2026-10-10", "status": "active",
        "effective_from": date(2014, 9, 1), "effective_until": None,
        "supersedes": None, "superseded_by": None,
        "document_name": "SEBI (Research Analysts) Regulations, 2014 (amended Oct 10, 2026)",
    },
    "ia_regulations_2013_amended_2025_11": {
        "policy_id": "ia_regulations_2013", "version": "2025-11-25", "status": "active",
        "effective_from": date(2013, 1, 1), "effective_until": None,
        "supersedes": None, "superseded_by": None,
        "document_name": "SEBI (Investment Advisers) Regulations, 2013 (amended Nov 25, 2025)",
    },
    "ia_accredited_investor_circular_2021_12": {
        "policy_id": "ia_accredited_investor_circular", "version": "2021-12-21", "status": "active",
        "effective_from": date(2021, 12, 21), "effective_until": None,
        "supersedes": None, "superseded_by": None,
        "document_name": "SEBI Circular IA accredited investors (Dec 21, 2021)",
    },
}


def populate_db(db_path: str) -> None:
    if os.path.exists(db_path):
        os.remove(db_path)
    url = f"sqlite:///{db_path}"
    engine = sa_create_engine(url, connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        for name, meta in DOC_META.items():
            txt_path = os.path.join(CORPUS_DIR, name + ".txt")
            with open(txt_path, encoding="utf-8") as f:
                text = f.read()
            content_hash = __import__("hashlib").sha256(text.encode()).hexdigest()
            doc = Document(
                document_id=name,
                document_name=meta["document_name"],
                content_hash=content_hash,
                ingested_at=datetime.now(timezone.utc),
            )
            session.add(doc)
            session.flush()
            # Sentence-aware chunks keep a rule and its exceptions/deadlines
            # together instead of splitting them mid-word across boundaries.
            chunks = chunk_by_sentences(text, max_chunk_size=800, overlap_sentences=0)
            for i, ct in enumerate(chunks):
                chunk = PolicyChunk(
                    chunk_id=f"{name}_ch{i}",
                    document_id=name,
                    text=ct,
                    policy_id=meta["policy_id"],
                    version=meta["version"],
                    status=meta["status"],
                    authority_level="global",
                    jurisdiction="all",
                    department="all",
                    audience="all",
                    effective_from=meta["effective_from"],
                    effective_until=meta["effective_until"],
                    owner="sebi",
                    supersedes=meta["supersedes"],
                    superseded_by=meta["superseded_by"],
                )
                session.add(chunk)
            session.commit()
    engine.dispose()
    print(f"[DB] Populated {len(DOC_META)} document(s)")


def load_golden(path: str) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def norm(s):
    import re
    return " ".join((s or "").split()).lower()


async def run_one(engine, query: str, qctx: dict) -> dict:
    provider = create_llm_provider()
    start = time.perf_counter()
    try:
        with Session(engine) as session:
            response, trace = await run_full_pipeline(
                session=session, query=query, k=settings.default_top_k,
                query_context=qctx, provider=provider,
            )
        elapsed = time.perf_counter() - start
        answer = response.get("answer")
        refusal = response.get("refusal") or {}
        outcome = trace.outcome.value
        answered = outcome == "answered" and answer is not None
        retries = getattr(trace, "retries", 0) or 0
        rc = (refusal.get("refusal_category") if refusal else None) or \
            (trace.refusal_category.value if trace.refusal_category else None)
        # strip refused_ prefix if present
        if rc and rc.startswith("refused_"):
            rc = rc[len("refused_"):]
        return {
            "answered": answered,
            "answer": answer or "",
            "refusal_category": rc,
            "outcome": outcome,
            "confidence": response.get("confidence", trace.final_confidence),
            "latency_s": round(elapsed, 3),
            "claims": trace.claims if answered else [],
            "failures": trace.failures,
            "retries": retries,
            "error": None,
        }
    except Exception as e:
        elapsed = time.perf_counter() - start
        return {
            "answered": False, "answer": "", "refusal_category": "provider_error",
            "outcome": "refused_provider_error", "confidence": 0.0,
            "latency_s": round(elapsed, 3), "claims": [], "failures": [],
            "retries": 0,
            "error": str(e),
        }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=DB_PATH)
    parser.add_argument("--golden", default=GOLDEN_FILE)
    parser.add_argument("--results", default=RESULTS_FILE)
    args = parser.parse_args()

    populate_db(args.db)
    engine = create_engine_and_tables(f"sqlite:///{args.db}")

    rows = load_golden(args.golden)
    print(f"Provider: {settings.llm_provider} / model={settings.nvidia_model}")
    print(f"Queries: {len(rows)}\n")

    results = []
    for i, row in enumerate(rows, 1):
        q = row["question"]
        ctx = row.get("context") or {}
        # Build query_context for Precedent
        as_of = ctx.get("as_of")
        try:
            cd = date.fromisoformat(as_of) if as_of else date.today()
        except Exception:
            cd = date.today()
        qctx = {"jurisdiction": "all", "department": "all", "authority_level": "global"}
        if ctx.get("entity_type"):
            qctx["entity_type"] = ctx["entity_type"]
        if ctx.get("client_type"):
            qctx["client_type"] = ctx["client_type"]
        if as_of:
            qctx["as_of"] = as_of
        print(f"[{i}/{len(rows)}] {row['id']}: {q}")
        r = await run_one(engine, q, qctx)
        results.append({"id": row["id"], "category": row["category"], **r,
                        "expected_outcome": row["expected_outcome"],
                        "expected_refusal_category": row["expected_refusal_category"],
                        "expected_key_facts": row["expected_key_facts"]})

        # Grade
        exp_outcome = row["expected_outcome"]  # answered / refused
        got_outcome = "answered" if r["answered"] else "refused"
        outcome_ok = (exp_outcome == got_outcome)
        # refusal category
        exp_rc = row["expected_refusal_category"]
        rc_ok = True
        if exp_rc is not None:
            rc_ok = (r["refusal_category"] == exp_rc)
        # key facts
        ans_norm = norm(r["answer"])
        kf_total = len(row["expected_key_facts"])
        kf_hit = sum(1 for kf in row["expected_key_facts"] if norm(kf) in ans_norm) if kf_total else 0
        kf_ok = (kf_hit == kf_total) if kf_total else True

        status = "OK" if (outcome_ok and rc_ok and kf_ok) else "MISMATCH"
        print(f"  {status} | got={got_outcome}/{r['refusal_category']} exp={exp_outcome}/{exp_rc} | "
              f"keyfacts={kf_hit}/{kf_total} | conf={r['confidence']:.3f} | {r['latency_s']}s")
        if r["answered"]:
            print(f"     answer: {r['answer'][:200]}")
        if r["failures"]:
            print(f"     failures: {len(r['failures'])} ({r['failures'][0]['message'][:120]})")
        print()

    # Compute summary metrics
    n = len(results)
    outcome_matches = sum(1 for r in results if (("answered" if r["answered"] else "refused") == r["expected_outcome"]))
    rc_matches = sum(1 for r in results if r["expected_refusal_category"] is None or r["refusal_category"] == r["expected_refusal_category"])
    kf_all = sum(1 for r in results if (not r["expected_key_facts"]) or all(norm(kf) in norm(r["answer"]) for kf in r["expected_key_facts"]))
    # Numeric/alias-normalized key-fact coverage
    def _norm_num(s):
        import re
        s = " ".join((s or "").split()).lower()
        s = s.replace("per cent", "%").replace("percent", "%")
        s = s.replace("lakhs", "lakh").replace("crores", "crore")
        for word, digit in (("zero", "0"), ("one", "1"), ("two", "2"), ("three", "3"),
                            ("four", "4"), ("five", "5"), ("six", "6"), ("seven", "7"),
                            ("eight", "8"), ("nine", "9"), ("ten", "10")):
            s = re.sub(rf"\b{word}\b", digit, s)
        # remove currency symbols and commas
        main = s.replace("₹", "").replace("rs.", "").replace("rs", "").replace(",", "").replace(" ", "")
        # expanded numeric values for lakh/crore suffixes (all occurrences)
        exps = set()
        for m in re.finditer(r"([0-9]+(?:\.[0-9]+)?)\s*(lakh|lakhs|crore|crores)", s):
            val = float(m.group(1))
            mult = 100000 if "lakh" in m.group(2) else 10000000
            exps.add(str(int(val * mult)))
        return main, exps
    def _kf_norm_hit(kf, ans):
        a_main, a_exps = _norm_num(ans)
        k_main, k_exps = _norm_num(kf)
        if k_main in a_main:
            return True
        if k_exps and all(e in a_exps or e in a_main for e in k_exps):
            return True
        # digit-only fallback (at least two digits to avoid trivial matches)
        kd = "".join(ch for ch in k_main if ch.isdigit())
        ad = "".join(ch for ch in a_main if ch.isdigit())
        return len(kd) >= 2 and kd in ad
    kf_norm_all = sum(1 for r in results if (not r["expected_key_facts"]) or all(_kf_norm_hit(kf, r["answer"]) for kf in r["expected_key_facts"]))
    # confusion matrix
    tp = sum(1 for r in results if r["expected_outcome"]=="answered" and r["answered"])
    tn = sum(1 for r in results if r["expected_outcome"]=="refused" and not r["answered"])
    fp = sum(1 for r in results if r["expected_outcome"]=="refused" and r["answered"])
    fn = sum(1 for r in results if r["expected_outcome"]=="answered" and not r["answered"])
    # latency percentiles
    lats = sorted(r["latency_s"] for r in results)
    def pct(p):
        if not lats: return 0.0
        idx = max(0, min(len(lats)-1, int(round((p/100.0)*(len(lats)-1)))))
        return lats[idx]
    p50 = pct(50); p95 = pct(95)
    errors = sum(1 for r in results if r["error"])
    total_retries = sum(r.get("retries", 0) for r in results)
    retried_queries = [r["id"] for r in results if r.get("retries", 0) > 0]
    retried_latency = sum(r["latency_s"] for r in results if r.get("retries", 0) > 0)
    total_latency = sum(r["latency_s"] for r in results)
    retry_latency_share = (retried_latency / total_latency) if total_latency else 0.0

    summary = {
        "n": n,
        "outcome_match": outcome_matches,
        "refusal_cat_match": rc_matches,
        "keyfacts_strict_all": kf_all,
        "keyfacts_norm_all": kf_norm_all,
        "errors": errors,
        "retries_total": total_retries,
        "retried_queries": retried_queries,
        "retry_latency_share": round(retry_latency_share, 4),
        "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
        "latency_p50_s": p50,
        "latency_p95_s": p95,
    }
    print("=" * 70)
    print(f"Outcome match:       {outcome_matches}/{n}")
    print(f"Refusal-cat match:   {rc_matches}/{n}")
    print(f"Key-facts (strict):  {kf_all}/{n}")
    print(f"Key-facts (norm):    {kf_norm_all}/{n}")
    print(f"Errors:              {errors}")
    print(f"Retries (schema-repair): {total_retries} across {len(retried_queries)} queries {retried_queries}")
    print(f"Retry latency share: {retry_latency_share:.3f}")
    print(f"Confusion matrix:    TP={tp} TN={tn} FP={fp} FN={fn}")
    print(f"Latency p50/p95:     {p50}s / {p95}s")

    with open(args.results, "w") as f:
        json.dump({"meta": {"provider": settings.llm_provider, "model": settings.nvidia_model,
                            "n_docs": len(DOC_META), "n_queries": len(rows)},
                   "summary": summary, "results": results},
                  f, indent=2, default=str)
    print(f"Saved {args.results}")


if __name__ == "__main__":
    asyncio.run(main())
