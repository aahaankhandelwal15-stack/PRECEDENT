"""Retrieval pipeline for Precedent V1 (FR-1.x through FR-7.x)."""

from __future__ import annotations

import math
import re
import uuid
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from sqlmodel import Session, select
from sqlalchemy import or_

from app.models import PolicyChunk
from app.schemas import (
    SubQuestion,
    DecompositionResponse,
    FilteredRetrievalResponse,
    RetrievalRelevance,
    EvidenceSufficiency,
    ConflictFlag,
    ChunkApplicability,
    RefusalCategory,
    RefusalResponse,
    TraceRecord,
    DEFAULT_REFUSAL_MESSAGES,
    Outcome,
)
from app.core.config import settings
from app.core.budget import ExecutionBudget
from app.core.confidence_scorer import compute_confidence_from_retrieval
from app.core.errors import ProviderError
from app.core.numeric import extract_numbers


DEFAULT_CONFIDENCE_THRESHOLD = settings.confidence_threshold
SCORE_CUTOFF_RATIO = 0.2

# Conflict detection: how much of the best chunk's question coverage a text needs to
# count as being about the question, and how alike two statements must be to be
# treated as rival versions of the same rule.
CONFLICT_RELEVANCE_RATIO = 0.75
STATEMENT_SIMILARITY = 0.8
NEGATIONS = {"not", "no", "never", "cannot", "without", "prohibited", "forbidden"}
DEFAULT_JURISDICTION = "headquarters"

STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "what", "how", "when", "where",
    "who", "why", "for", "of", "to", "in", "on", "at", "by", "with", "from",
}

DECOMPOSITION_PATTERNS = [
    (r"what (?:is|are) (?:the )?(.+?)(?:\?|$)", "definition"),
    (r"how (?:to|do|does) (.+?)(?:\?|$)", "process"),
    (r"when (.+?)(?:\?|$)", "timing"),
    (r"where (.+?)(?:\?|$)", "location"),
    (r"who (.+?)(?:\?|$)", "actor"),
    (r"why (.+?)(?:\?|$)", "reason"),
    (r"(?:eligibility|eligible) (.+?)(?:\?|$)", "eligibility"),
    (r"(?:maximum|max|limit|cap) (.+?)(?:\?|$)", "maximum"),
    (r"(?:minimum|min) (.+?)(?:\?|$)", "minimum"),
    (r"(?:approval|approve) (.+?)(?:\?|$)", "approval"),
    (r"(?:reimburse|reimbursement) (.+?)(?:\?|$)", "reimbursement"),
]


# ============================================================
# Question Decomposition (FR-2.1)
# ============================================================

def decompose_question(query: str, max_sub_questions: int = 5) -> DecompositionResponse:
    """Decompose a complex question into sub-questions using simple patterns."""
    query_lower = query.lower().strip()
    parts = re.split(r"\s+(?:and|or)\s+|[,;]\s*", query_lower)
    parts = [p.strip() for p in parts if p.strip() and len(p.strip()) > 10]

    if len(parts) > 1:
        sub_questions = [
            SubQuestion(question=part if part.endswith("?") else part + "?", focus=_infer_focus(part))
            for part in parts[:max_sub_questions]
        ]
    else:
        sub_questions = _pattern_decompose(query, max_sub_questions)

    if not sub_questions:
        sub_questions = [SubQuestion(question=query, focus=_infer_focus(query))]

    return DecompositionResponse(
        sub_questions=sub_questions[:max_sub_questions],
        original_query=query,
    )


def _pattern_decompose(query: str, max_sub: int) -> List[SubQuestion]:
    """Decompose using regex patterns."""
    sub_questions = []
    query_lower = query.lower()
    for pattern, focus in DECOMPOSITION_PATTERNS:
        for match in re.findall(pattern, query_lower):
            sq = match.strip()
            if len(sq) > 5:
                if not sq.endswith("?"):
                    sq += "?"
                sub_questions.append(SubQuestion(question=sq, focus=focus))

    seen = set()
    unique = []
    for sq in sub_questions:
        if sq.question not in seen:
            seen.add(sq.question)
            unique.append(sq)
    return unique[:max_sub]


def _infer_focus(question: str) -> str:
    """Infer focus area from question text."""
    q = question.lower()
    if any(w in q for w in ["eligib", "qualif"]):
        return "eligibility"
    if any(w in q for w in ["maximum", "max", "limit", "cap", "amount"]):
        return "maximum"
    if any(w in q for w in ["minimum", "min"]):
        return "minimum"
    if any(w in q for w in ["approval", "approve", "authoriz"]):
        return "approval"
    if any(w in q for w in ["reimburse", "reimbursement", "expense"]):
        return "reimbursement"
    if any(w in q for w in ["process", "procedure", "how"]):
        return "process"
    return "general"


# ============================================================
# Chunk Retrieval (FR-2.2, FR-2.3)
# ============================================================

def _extract_query_terms(query: str) -> List[str]:
    """Extract meaningful terms, normalizing simple English plurals."""
    words = re.findall(r"\b\w+\b", (query or "").lower())
    terms = []
    for w in words:
        if w in STOP_WORDS or len(w) <= 2:
            continue
        terms.append(w)
        if len(w) > 3 and w.endswith("ies"):
            terms.append(w[:-3] + "y")
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            terms.append(w[:-1])
    return terms


def retrieve_chunks(
    session: Session,
    query: str,
    k: int = 5,
    sub_questions: Optional[List[str]] = None,
    query_context: Optional[Dict[str, Any]] = None,
) -> Tuple[List[PolicyChunk], List[float]]:
    """Retrieve relevant chunks with simple lexical (BM25) matching."""
    query_terms = set(_extract_query_terms(query))
    for sq in sub_questions or []:
        query_terms.update(_extract_query_terms(sq))

    if not query_terms:
        return [], []

    conditions = [PolicyChunk.text.ilike(f"%{term}%") for term in query_terms]
    chunks = session.exec(select(PolicyChunk).where(or_(*conditions))).all()

    scored = _bm25_score_chunks(chunks, query_terms)
    scored.sort(key=lambda x: x[1], reverse=True)

    # Drop negligible-score chunks so noise does not pollute top-k or conflict checks.
    if scored and scored[0][1] > 0:
        cutoff = scored[0][1] * SCORE_CUTOFF_RATIO
        filtered = [(c, s) for c, s in scored if s >= cutoff]
        if filtered:
            scored = filtered

    top = scored[:k]
    return [c for c, _ in top], [s for _, s in top]


def _bm25_score_chunks(
    chunks: List[PolicyChunk],
    query_terms: set,
    k1: float = 1.5,
    b: float = 0.75,
) -> List[Tuple[PolicyChunk, float]]:
    """Score chunks with BM25 over the given query terms."""
    if not chunks:
        return []
    terms = [t for t in query_terms if t]
    if not terms:
        return [(c, 0.0) for c in chunks]

    texts = [(c.text or "").lower() for c in chunks]
    doc_lengths = [len(re.findall(r"\b\w+\b", text)) for text in texts]
    n_docs = len(chunks)
    avgdl = (sum(doc_lengths) / n_docs) or 1.0
    df = {t: sum(1 for text in texts if t in text) for t in terms}

    scored = []
    for chunk, text, dl in zip(chunks, texts, doc_lengths):
        score = 0.0
        for term in terms:
            tf = text.count(term)
            if not tf:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (tf * (k1 + 1.0)) / denom
        scored.append((chunk, float(score)))
    return scored


# ============================================================
# Authority & Applicability Filtering (FR-3.x)
# ============================================================

def filter_chunks_by_authority(
    chunks: List[PolicyChunk],
    query_context: Dict[str, Any],
    current_date: Optional[date] = None,
    query: str = "",
) -> Tuple[List[PolicyChunk], List[ChunkApplicability], ConflictFlag]:
    """Filter chunks by authority, applicability, and temporal validity."""
    if current_date is None:
        current_date = date.today()

    query_jurisdiction = query_context.get("jurisdiction", DEFAULT_JURISDICTION)
    query_department = query_context.get("department", "all")
    query_authority_min = query_context.get("authority_level", "departmental")

    authority_order = {"global": 3, "regional": 2, "departmental": 1}
    min_authority_level = authority_order.get(query_authority_min, 1)

    filtered = []
    applicability_list = []

    for chunk in chunks:
        within_window = True
        if chunk.effective_from and chunk.effective_from > current_date:
            within_window = False
        if chunk.effective_until and chunk.effective_until < current_date:
            within_window = False

        is_active = chunk.status == "active"
        is_superseded = chunk.status == "superseded" or chunk.superseded_by is not None
        jurisdiction_match = (
            chunk.jurisdiction == query_jurisdiction
            or chunk.jurisdiction == "all"
            or query_jurisdiction == "all"
        )
        department_match = (
            chunk.department == query_department
            or chunk.department == "all"
            or query_department == "all"
        )
        authority_sufficient = authority_order.get(chunk.authority_level, 1) >= min_authority_level

        is_applicable = (
            is_active
            and within_window
            and jurisdiction_match
            and department_match
            and authority_sufficient
            and not is_superseded
        )

        applicability_list.append(ChunkApplicability(
            chunk_id=chunk.chunk_id,
            authority_level=chunk.authority_level,
            jurisdiction_match=jurisdiction_match,
            department_match=department_match,
            within_effective_window=within_window,
            is_superseded=is_superseded,
            superseded_by=chunk.superseded_by,
            is_authoritative=is_applicable,
        ))
        if is_applicable:
            filtered.append(chunk)

    # Only applicable chunks can conflict: another region's rule is not a rival.
    conflict_flag = _detect_conflicts(filtered, query)
    return filtered, applicability_list, conflict_flag


def resolve_applicability_context(
    session: Session,
    query: str,
    query_context: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, str]]]:
    """Fill in jurisdiction and department the caller left out (FR-3.2).

    A value the question names wins over the default. Returns the completed context
    and, for the trace, where each value came from.
    """
    resolved = dict(query_context)
    sources = {}
    text = query.lower()
    # A department name is often an ordinary word, so require "<name> department/team".
    for field, column, suffix, default in (
        ("jurisdiction", PolicyChunk.jurisdiction, "", DEFAULT_JURISDICTION),
        ("department", PolicyChunk.department, r"\s+(?:department|team)", "all"),
    ):
        if resolved.get(field):
            source = "request"
        else:
            named = [
                value for value in session.exec(select(column).distinct()).all()
                if value != "all"
                and re.search(rf"(?<!\w){re.escape(value.lower())}{suffix}(?!\w)", text)
            ]
            # Naming several is ambiguous; fall back to the default.
            source = "question" if len(named) == 1 else "default"
            resolved[field] = named[0] if len(named) == 1 else default
        sources[field] = {"value": resolved[field], "source": source}
    return resolved, sources


def _question_coverage(text: str, query_terms: set) -> int:
    """How many of the question's terms appear in text."""
    return len(query_terms & set(_extract_query_terms(text)))


def _statements_contradict(a: str, b: str) -> bool:
    """True if two near-identical statements differ in a number or a negation."""
    def parse(sentence):
        words = set(re.findall(r"[^\W\d_]+", sentence.lower())) - STOP_WORDS
        numbers = {key for _, key in extract_numbers(sentence)}
        return words - NEGATIONS, numbers, bool(words & NEGATIONS)

    words_a, numbers_a, negated_a = parse(a)
    words_b, numbers_b, negated_b = parse(b)
    if min(len(words_a), len(words_b)) < 3:
        return False
    if len(words_a & words_b) / len(words_a | words_b) < STATEMENT_SIMILARITY:
        return False
    return negated_a != negated_b or bool(
        numbers_a and numbers_b and numbers_a.isdisjoint(numbers_b)
    )


def _detect_conflicts(chunks: List[PolicyChunk], query: str = "") -> ConflictFlag:
    """Detect rival applicable chunks that bear on the question (FR-3.3).

    Two cases: two versions of one policy in force at once (ingest retires a properly
    superseded version, so this means nobody declared which governs), and different
    policies whose statements contradict each other.
    """
    query_terms = set(_extract_query_terms(query))
    coverage = {c.chunk_id: _question_coverage(c.text, query_terms) for c in chunks}
    needed = CONFLICT_RELEVANCE_RATIO * max(coverage.values(), default=0)
    relevant = [c for c in chunks if coverage[c.chunk_id] >= needed]
    statements = {
        c.chunk_id: [
            s for s in re.split(r"(?<=[.!?;])\s+", c.text)
            if _question_coverage(s, query_terms) >= needed
        ]
        for c in relevant
    }

    conflict_details = []
    seen_versions = set()
    for i, c1 in enumerate(relevant):
        for c2 in relevant[i + 1:]:
            if c1.policy_id == c2.policy_id:
                pair = (c1.policy_id, *sorted((c1.version, c2.version)))
                if c1.version == c2.version or pair in seen_versions:
                    continue
                seen_versions.add(pair)
            elif not any(
                _statements_contradict(a, b)
                for a in statements[c1.chunk_id] for b in statements[c2.chunk_id]
            ):
                continue
            conflict_details.append({
                "policy_id": c1.policy_id,
                "policy_id_b": c2.policy_id,
                "version_a": c1.version,
                "version_b": c2.version,
                "chunk_a": c1.chunk_id,
                "chunk_b": c2.chunk_id,
                "text_a": c1.text[:200],
                "text_b": c2.text[:200],
            })

    first = conflict_details[0] if conflict_details else None
    return ConflictFlag(
        has_conflict=first is not None,
        conflict_details=conflict_details,
        conflict_pairing=(first["chunk_a"], first["chunk_b"]) if first else None,
    )


# ============================================================
# Evidence Sufficiency (FR-4.x)
# ============================================================

def assess_evidence_sufficiency(
    sub_questions: List[SubQuestion],
    filtered_chunks: List[PolicyChunk],
    chunk_applicability: List[ChunkApplicability],
) -> EvidenceSufficiency:
    """Assess if retrieved evidence covers all sub-questions."""
    if not sub_questions:
        return EvidenceSufficiency(
            score=1.0,
            covered_sub_questions=0,
            total_sub_questions=0,
            missing_sub_questions=[],
        )

    app_by_id = {a.chunk_id: a for a in chunk_applicability}
    chunk_terms = {c.chunk_id: set(_extract_query_terms(c.text)) for c in filtered_chunks}

    covered = 0
    missing = []
    for sq in sub_questions:
        sq_terms = set(_extract_query_terms(sq.question))
        has_coverage = any(
            app_by_id.get(c.chunk_id) is not None
            and app_by_id[c.chunk_id].is_authoritative
            and bool(sq_terms & chunk_terms[c.chunk_id])
            for c in filtered_chunks
        )
        if has_coverage:
            covered += 1
        else:
            missing.append(sq.question)

    total = len(sub_questions)
    return EvidenceSufficiency(
        score=covered / total if total else 1.0,
        covered_sub_questions=covered,
        total_sub_questions=total,
        missing_sub_questions=missing,
    )


# ============================================================
# Retrieval Relevance (FR-2.x)
# ============================================================

def assess_retrieval_relevance(
    query: str,
    retrieved_chunks: List[PolicyChunk],
) -> RetrievalRelevance:
    """Assess how relevant retrieved chunks are to the query by term coverage."""
    if not retrieved_chunks:
        return RetrievalRelevance(score=0.0, reason="No chunks retrieved")

    query_terms = set(_extract_query_terms(query))
    if not query_terms:
        return RetrievalRelevance(score=0.0, reason="No query terms")

    best_score = 0.0
    for chunk in retrieved_chunks:
        text = (chunk.text or "").lower()
        hits = sum(1 for term in query_terms if term in text)
        best_score = max(best_score, hits / len(query_terms))

    if best_score >= 0.7:
        reason = "High relevance - strong term overlap"
    elif best_score >= 0.4:
        reason = "Moderate relevance - partial term overlap"
    elif best_score > 0:
        reason = "Low relevance - minimal term overlap"
    else:
        reason = "No relevance - no term overlap"

    return RetrievalRelevance(score=best_score, reason=reason)


# ============================================================
# Refusal Logic (FR-7.x)
# ============================================================

def _build_refusal_response(
    refusal_category: RefusalCategory,
    trace_id: str,
    details: Optional[Dict[str, Any]] = None,
) -> RefusalResponse:
    """Build a structured refusal response."""
    return RefusalResponse(
        refusal_category=refusal_category,
        reason=DEFAULT_REFUSAL_MESSAGES.get(refusal_category, "Unable to answer"),
        trace_id=trace_id,
        suggestions=_get_refusal_suggestions(refusal_category),
    )


def _get_refusal_suggestions(category: RefusalCategory) -> List[str]:
    """Get helpful suggestions for each refusal category."""
    suggestions = {
        RefusalCategory.NO_EVIDENCE: [
            "Try rephrasing your question with different keywords",
            "Check if the policy document has been ingested",
        ],
        RefusalCategory.LOW_CONFIDENCE: [
            "The available evidence is insufficient for a confident answer",
            "Consider consulting the policy document directly",
        ],
        RefusalCategory.LOW_CONFIDENCE_GENERATION: [
            "Consult the cited policy document directly",
            "Try a more specific question",
        ],
        RefusalCategory.CONFLICTING_EVIDENCE: [
            "Multiple authoritative policies conflict on this topic",
            "Consult your compliance team for resolution",
        ],
        RefusalCategory.INAPPLICABLE_EVIDENCE: [
            "The retrieved policies may not apply to your situation",
            "Verify your query context (jurisdiction, department, role)",
        ],
        RefusalCategory.STALE_EVIDENCE: [
            "The relevant policy has been superseded or expired",
            "Check for updated policy versions",
        ],
        RefusalCategory.INSUFFICIENT_AUTHORITY: [
            "The retrieved policy lacks sufficient authority for this question",
            "Consult your compliance team",
        ],
        RefusalCategory.BUDGET_EXCEEDED: [
            "The query exceeded execution budget limits",
            "Try a simpler or more specific question",
        ],
        RefusalCategory.PROVIDER_ERROR: [
            "A system error occurred",
            "Please try again later",
        ],
        RefusalCategory.VALIDATION_ERROR: [
            "The generated response failed validation",
            "Please try again",
        ],
    }
    return suggestions.get(category, [])


def _should_short_circuit_to_refusal(
    found: bool,
    empty_corpus: bool,
    conflict_flag: ConflictFlag,
    authority_flags: Dict[str, Any],
    evidence_sufficiency: EvidenceSufficiency,
    retrieval_relevance: RetrievalRelevance,
) -> Tuple[bool, Optional[RefusalCategory]]:
    """Check if the pipeline should refuse before generation."""
    if empty_corpus or not found:
        return True, RefusalCategory.NO_EVIDENCE
    if conflict_flag.has_conflict:
        return True, RefusalCategory.CONFLICTING_EVIDENCE
    if not authority_flags.get("within_effective_window", True):
        return True, RefusalCategory.STALE_EVIDENCE
    if authority_flags.get("is_superseded", False):
        return True, RefusalCategory.STALE_EVIDENCE
    if evidence_sufficiency.score < settings.min_evidence_sufficiency:
        return True, RefusalCategory.INAPPLICABLE_EVIDENCE
    if retrieval_relevance.score < settings.min_retrieval_relevance:
        return True, RefusalCategory.NO_EVIDENCE
    return False, None


# ============================================================
# Main Pipeline Function
# ============================================================

async def run_retrieval_pipeline(
    session: Session,
    query: str,
    k: int = 5,
    query_context: Optional[Dict[str, Any]] = None,
    budget: Optional[ExecutionBudget] = None,
) -> Tuple[FilteredRetrievalResponse, TraceRecord]:
    """Run the retrieval pipeline: decompose, retrieve, filter, assess, decide."""
    trace_id = str(uuid.uuid4())
    if budget is None:
        budget = ExecutionBudget()
    budget.start_wall_timer()

    query_context, applicability_context = resolve_applicability_context(
        session, query, query_context or {}
    )
    trace_chunks = []
    trace_failures = []

    try:
        # Step 1: Decompose
        budget.assert_llm_calls_limit("decompose_question")
        decomposition = decompose_question(query, max_sub_questions=5)
        budget.consume_llm_call(cost=0.001)

        # Step 2: Retrieve (over-fetch so superseded/non-applicable chunks do not
        # consume all top-k slots before authority filtering).
        budget.assert_llm_calls_limit("retrieve_chunks")
        fetch_k = max(k * 3, 15)
        chunks, similarities = retrieve_chunks(
            session, query, k=fetch_k,
            sub_questions=[sq.question for sq in decomposition.sub_questions],
            query_context=query_context,
        )
        budget.consume_llm_call(cost=0.001)
        sim_by_id = {c.chunk_id: s for c, s in zip(chunks, similarities)}

        # Step 3: Filter by authority/applicability, then take top-k applicable
        filtered_all, applicability_all, conflict_flag = filter_chunks_by_authority(
            chunks, query_context, query=query
        )
        filtered_chunks = filtered_all[:k]
        selected_ids = {c.chunk_id for c in filtered_chunks}
        applicability_list = [a for a in applicability_all if a.chunk_id in selected_ids]
        flags_applicability = applicability_list if filtered_chunks else applicability_all

        for chunk in filtered_chunks:
            trace_chunks.append({
                "chunk_id": chunk.chunk_id,
                "similarity": sim_by_id.get(chunk.chunk_id, 0.0),
                "text_preview": chunk.text[:200],
                "policy_id": chunk.policy_id,
                "version": chunk.version,
                "authority_level": chunk.authority_level,
            })

        # Step 4: Assess evidence sufficiency and retrieval relevance
        evidence_sufficiency = assess_evidence_sufficiency(
            decomposition.sub_questions, filtered_chunks, applicability_list
        )
        retrieval_relevance = assess_retrieval_relevance(
            query, filtered_chunks if filtered_chunks else chunks
        )

        # Step 5: Aggregate authority flags and compute retrieval confidence
        authority_flags = _aggregate_authority_flags(flags_applicability, conflict_flag)
        confidence = compute_confidence_from_retrieval(
            retrieval_relevance=retrieval_relevance.score,
            evidence_sufficiency=evidence_sufficiency.score,
            authority_flags=authority_flags,
        )

        # Step 6: Check for short-circuit refusal
        should_refuse_early, refusal_cat = _should_short_circuit_to_refusal(
            found=len(chunks) > 0,
            empty_corpus=len(chunks) == 0,
            conflict_flag=conflict_flag,
            authority_flags=authority_flags,
            evidence_sufficiency=evidence_sufficiency,
            retrieval_relevance=retrieval_relevance,
        )

        if conflict_flag.has_conflict:
            for detail in conflict_flag.conflict_details:
                trace_failures.append({
                    "category": "conflicting_evidence",
                    "message": f"Conflict detected between {detail.get('chunk_a')} and {detail.get('chunk_b')}",
                    "retryable": False,
                    "details": detail,
                })

        confidence_inputs = {
            "retrieval_relevance": retrieval_relevance.score,
            "evidence_sufficiency": evidence_sufficiency.score,
            "claim_verifications": [],
            "authority_flags": authority_flags,
            "applicability_context": applicability_context,
        }

        if should_refuse_early:
            outcome = Outcome(f"refused_{refusal_cat.value}")
            refusal_category = refusal_cat
            final_confidence = confidence.final_confidence
        else:
            answered = confidence.final_confidence >= DEFAULT_CONFIDENCE_THRESHOLD
            outcome = Outcome.ANSWERED if answered else Outcome.REFUSED_LOW_CONFIDENCE
            refusal_category = None if answered else RefusalCategory.LOW_CONFIDENCE
            final_confidence = confidence.final_confidence

        trace = TraceRecord(
            trace_id=trace_id,
            query_text=query,
            sub_questions=[sq.question for sq in decomposition.sub_questions],
            chunk_results=trace_chunks,
            claims=[],
            confidence_inputs=confidence_inputs,
            final_confidence=final_confidence,
            outcome=outcome,
            refusal_category=refusal_category,
            execution_budget=budget.to_dict(),
            provider="mock",
            model="retrieval_pipeline_v1",
            retries=budget.retries,
            failures=trace_failures,
            latency_ms=int(budget.wall_time_ms),
        )

        response = FilteredRetrievalResponse(
            chunks=[c.text for c in filtered_chunks],
            chunk_ids=[c.chunk_id for c in filtered_chunks],
            chunk_metadata=[_chunk_metadata_dict(c) for c in filtered_chunks],
            found=len(filtered_chunks) > 0,
            empty_corpus=len(chunks) == 0,
            conflict_flag=conflict_flag,
            ranked_ids=[c.chunk_id for c in filtered_chunks],
            trace_id=trace_id,
            retrieval_relevance=retrieval_relevance,
            evidence_sufficiency=evidence_sufficiency,
            authority_flags=authority_flags,
        )
        return response, trace

    except ProviderError as e:
        budget.consume_retry()
        trace_failures.append({
            "category": e.category.value,
            "message": e.safe_message,
            "retryable": e.retryable,
            "diagnostic_code": e.diagnostic_code,
        })
        raise


def _chunk_metadata_dict(chunk: PolicyChunk) -> Dict[str, Any]:
    """Serialize chunk provenance metadata for the response and generation prompt."""
    return {
        "policy_id": chunk.policy_id,
        "version": chunk.version,
        "authority_level": chunk.authority_level,
        "document_id": chunk.document_id,
        "status": chunk.status,
        "jurisdiction": chunk.jurisdiction,
        "department": chunk.department,
        "effective_from": chunk.effective_from.isoformat() if chunk.effective_from else None,
        "effective_until": chunk.effective_until.isoformat() if chunk.effective_until else None,
        "supersedes": chunk.supersedes,
        "superseded_by": chunk.superseded_by,
    }


def _aggregate_authority_flags(
    applicability_list: List[ChunkApplicability],
    conflict_flag: ConflictFlag,
) -> Dict[str, Any]:
    """Aggregate authority flags from chunk applicability list."""
    if not applicability_list:
        return {
            "has_conflict": conflict_flag.has_conflict,
            "conflict_details": conflict_flag.conflict_details,
            "authority_level": "none",
            "jurisdiction_match": False,
            "department_match": False,
            "within_effective_window": False,
            "is_superseded": False,
            "is_authoritative": False,
        }

    authoritative_chunks = [a for a in applicability_list if a.is_authoritative]
    if authoritative_chunks:
        authority_order = {"global": 3, "regional": 2, "departmental": 1}
        max_auth = max(authoritative_chunks, key=lambda a: authority_order.get(a.authority_level, 0))
        chosen = max_auth
        is_authoritative = True
    else:
        chosen = applicability_list[0]
        is_authoritative = False

    return {
        "has_conflict": conflict_flag.has_conflict,
        "conflict_details": conflict_flag.conflict_details,
        "authority_level": chosen.authority_level,
        "jurisdiction_match": chosen.jurisdiction_match,
        "department_match": chosen.department_match,
        "within_effective_window": chosen.within_effective_window,
        "is_superseded": chosen.is_superseded,
        "is_authoritative": is_authoritative,
    }
