"""Generation Engine for Precedent V1.

Integrates the LLM provider with generation prompts to produce grounded,
verifiable answers with audit trails.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.schemas import (
    SubQuestion,
    FilteredRetrievalResponse,
    ClaimVerificationResult,
    RefusalCategory,
    Outcome,
    TraceRecord,
    DEFAULT_REFUSAL_MESSAGES,
    QueryResponse,
    RefusalResponse,
)
from app.core.llm_provider import LLMProvider, LLMMessage, LLMResponse, generate_response
from app.core.generation_prompts import (
    GenerationContext,
    build_generation_prompt,
    parse_generation_response,
)
from app.core.confidence_scorer import compute_confidence_from_generation, should_refuse
from app.core.budget import ExecutionBudget
from app.core.config import settings
from app.core.errors import ProviderError
from app.core.numeric import extract_numbers, source_number_keys
from app.core.retrieval import STOP_WORDS, _build_refusal_response, run_retrieval_pipeline

# Confidence multiplier when the answer text contains a number its sources do not.
NUMERIC_MISMATCH_PENALTY = 0.8
WITHHELD_NOTICE = "(Part of the generated answer was withheld because it could not be verified.)"


@dataclass
class GenerationResult:
    """Result of the generation phase."""
    answer: Optional[str]
    claims: List[ClaimVerificationResult]
    refusal: Optional[Dict[str, Any]]
    confidence: float
    trace_id: str
    raw_llm_response: Optional[LLMResponse] = None
    verification_failures: List[Dict[str, Any]] = field(default_factory=list)


async def run_generation_phase(
    retrieval_response: FilteredRetrievalResponse,
    query: str,
    sub_questions: List[SubQuestion],
    query_context: Optional[Dict[str, Any]] = None,
    budget: Optional[ExecutionBudget] = None,
    provider: Optional[LLMProvider] = None,
) -> Tuple[GenerationResult, TraceRecord]:
    """Run the generation phase: build prompt, call LLM, verify claims, decide."""
    trace_id = str(uuid.uuid4())
    if budget is None:
        budget = ExecutionBudget()
    budget.start_wall_timer()

    trace_chunks = []
    trace_failures = []
    verification_failures = []

    try:
        authority_flags = dict(retrieval_response.authority_flags)
        authority_flags["has_conflict"] = retrieval_response.conflict_flag.has_conflict

        should_refuse_early, refusal_cat = _check_generation_refusal(
            retrieval_response, authority_flags
        )
        if should_refuse_early:
            return _build_refusal_result(
                trace_id, query, sub_questions, retrieval_response,
                refusal_cat, budget, trace_chunks, trace_failures,
            )

        context = _build_generation_context(
            retrieval_response, query, sub_questions, query_context
        )
        messages = build_generation_prompt(context)

        llm_response = await generate_response(
            messages=messages,
            budget=budget,
            provider=provider,
            temperature=0.0,
        )

        # Parse and validate response. On malformed JSON, do ONE repair retry.
        try:
            parsed_response = parse_generation_response(llm_response.content)
        except (ValueError, json.JSONDecodeError):
            repair_messages = list(messages)
            if (llm_response.content or "").strip():
                repair_messages.append(
                    LLMMessage(role="assistant", content=llm_response.content[:4000])
                )
            repair_messages.append(
                LLMMessage(
                    role="user",
                    content=(
                        "Your previous response was not valid JSON. Return ONLY the JSON object "
                        "with the schema from the system prompt. Escape quotes inside strings and "
                        "keep the complete answer and claims array."
                    ),
                )
            )
            budget.consume_retry()
            try:
                retry_response = await generate_response(
                    messages=repair_messages,
                    budget=budget,
                    provider=provider,
                    temperature=0.0,
                )
                parsed_response = parse_generation_response(retry_response.content)
                llm_response = retry_response
            except Exception as e:
                trace_failures.append({
                    "category": "validation_error",
                    "message": f"Generation output validation failed: {str(e)}",
                    "retryable": False,
                    "details": {"raw_response": (llm_response.content or "")[:500]},
                })
                return _build_refusal_result(
                    trace_id, query, sub_questions, retrieval_response,
                    RefusalCategory.VALIDATION_ERROR, budget, trace_chunks, trace_failures,
                )

        # Explicit model refusal or empty answer -> refuse.
        refusal_data = parsed_response.get("refusal")
        answer_candidate = parsed_response.get("answer")
        if refusal_data:
            try:
                cat = RefusalCategory(refusal_data.get("refusal_category", "no_evidence"))
            except ValueError:
                cat = RefusalCategory.NO_EVIDENCE
            return _build_refusal_result(
                trace_id, query, sub_questions, retrieval_response,
                cat, budget, trace_chunks, trace_failures,
            )
        if not answer_candidate or not str(answer_candidate).strip():
            return _build_refusal_result(
                trace_id, query, sub_questions, retrieval_response,
                RefusalCategory.NO_EVIDENCE, budget, trace_chunks, trace_failures,
            )

        # Extract claims and verify them against the retrieved chunks.
        claims, claim_failures, numeric_validations = _extract_and_verify_claims(
            parsed_response, context
        )
        verification_failures.extend(claim_failures)
        verified = [c for c in claims if c.is_valid]

        answer_numbers = _check_numbers(
            str(answer_candidate), [c.chunk_id for c in verified], context, "answer"
        )
        numeric_validations.extend(answer_numbers)
        bad_numbers = [n["value"] for n in answer_numbers if n["status"] == "unsupported"]
        if bad_numbers:
            verification_failures.append({
                "category": "numeric_mismatch",
                "message": f"Answer contains numbers not in its cited sources: {bad_numbers}",
                "retryable": False,
                "details": {"answer": str(answer_candidate)[:500]},
            })

        # The prose cannot be trusted once any part fails, so keep only verified claims.
        if verified and (bad_numbers or len(verified) < len(parsed_response["claims"])):
            answer_candidate = "\n".join([c.claim_text for c in verified] + [WITHHELD_NOTICE])

        confidence_components = compute_confidence_from_generation(
            retrieval_relevance=retrieval_response.retrieval_relevance.score,
            evidence_sufficiency=retrieval_response.evidence_sufficiency.score,
            claim_verifications=claims,
            authority_flags=authority_flags,
        )
        final_confidence = confidence_components.final_confidence
        if bad_numbers:
            final_confidence *= NUMERIC_MISMATCH_PENALTY

        refuse, refusal_cat = should_refuse(
            final_confidence=final_confidence,
            authority_flags=authority_flags,
            evidence_sufficiency=retrieval_response.evidence_sufficiency.score,
            retrieval_relevance=retrieval_response.retrieval_relevance.score,
        )
        if refuse:
            return _build_refusal_result(
                trace_id, query, sub_questions, retrieval_response,
                refusal_cat, budget, trace_chunks, trace_failures + verification_failures,
                final_confidence, claims, numeric_validations, llm_response,
            )

        trace = TraceRecord(
            trace_id=trace_id,
            query_text=query,
            sub_questions=[sq.question for sq in sub_questions],
            chunk_results=trace_chunks,
            claims=[_claim_to_dict(c) for c in claims],
            confidence_inputs={
                "retrieval_relevance": retrieval_response.retrieval_relevance.score,
                "evidence_sufficiency": retrieval_response.evidence_sufficiency.score,
                "claim_verifications": [_claim_to_dict(c) for c in claims],
                "authority_flags": authority_flags,
            },
            final_confidence=final_confidence,
            outcome=Outcome.ANSWERED,
            refusal_category=None,
            execution_budget=budget.to_dict(),
            provider=llm_response.provider,
            model=llm_response.model,
            retries=budget.retries,
            failures=trace_failures + verification_failures,
            latency_ms=int(budget.wall_time_ms),
            numeric_validations=numeric_validations,
        )

        result = GenerationResult(
            answer=answer_candidate,
            claims=claims,
            refusal=None,
            confidence=final_confidence,
            trace_id=trace_id,
            raw_llm_response=llm_response,
            verification_failures=verification_failures,
        )
        return result, trace

    except ProviderError as e:
        trace_failures.append({
            "category": e.category.value,
            "message": e.safe_message,
            "retryable": e.retryable,
            "diagnostic_code": e.diagnostic_code,
        })
        raise


def _check_generation_refusal(
    retrieval_response: FilteredRetrievalResponse,
    authority_flags: Dict[str, Any],
) -> Tuple[bool, Optional[RefusalCategory]]:
    """Check if we should refuse before generation."""
    if retrieval_response.conflict_flag.has_conflict:
        return True, RefusalCategory.CONFLICTING_EVIDENCE
    if not authority_flags.get("within_effective_window", True):
        return True, RefusalCategory.STALE_EVIDENCE
    if authority_flags.get("is_superseded", False):
        return True, RefusalCategory.STALE_EVIDENCE
    if not authority_flags.get("jurisdiction_match", True):
        return True, RefusalCategory.INAPPLICABLE_EVIDENCE
    if not authority_flags.get("department_match", True):
        return True, RefusalCategory.INAPPLICABLE_EVIDENCE
    if not authority_flags.get("is_authoritative", False):
        return True, RefusalCategory.INSUFFICIENT_AUTHORITY
    if retrieval_response.evidence_sufficiency.score < settings.min_evidence_sufficiency:
        return True, RefusalCategory.INAPPLICABLE_EVIDENCE
    return False, None


def _build_generation_context(
    retrieval_response: FilteredRetrievalResponse,
    query: str,
    sub_questions: List[SubQuestion],
    query_context: Optional[Dict[str, Any]] = None,
) -> GenerationContext:
    """Build generation context from the retrieval response."""
    return GenerationContext(
        query=query,
        sub_questions=[sq.question for sq in sub_questions],
        chunks=retrieval_response.chunks,
        chunk_ids=retrieval_response.chunk_ids,
        chunk_metadata=retrieval_response.chunk_metadata,
        conflict_flag=retrieval_response.conflict_flag,
        evidence_sufficiency=retrieval_response.evidence_sufficiency,
        query_context=query_context,
    )


def _extract_and_verify_claims(
    parsed_response: Dict[str, Any],
    context: GenerationContext,
) -> Tuple[List[ClaimVerificationResult], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Verify each claim's quote and numbers. Returns (claims, failures, numeric checks)."""
    claims = []
    failures = []
    numeric_validations = []

    for claim_data in parsed_response.get("claims", []):
        try:
            claim = ClaimVerificationResult(
                is_valid=claim_data["is_valid"],
                confidence=claim_data["confidence"],
                quoted_span=claim_data["quoted_span"],
                chunk_id=claim_data["chunk_id"],
                claim_text=claim_data["claim_text"],
                verification_notes=claim_data.get("verification_notes"),
            )
            try:
                _verify_quoted_span(claim, context.chunks, context.chunk_ids)
                checks = _check_numbers(claim.claim_text, [claim.chunk_id], context, "claim")
                numeric_validations.extend(checks)
                bad = [n["value"] for n in checks if n["status"] == "unsupported"]
                if bad:
                    raise ValueError(f"Numbers not found in cited chunk: {bad}")
            except Exception as e:
                claim.is_valid = False
                failures.append({
                    "category": "claim_verification_error",
                    "message": f"Failed to verify claim: {str(e)}",
                    "retryable": False,
                    "details": {"claim_data": claim_data},
                })
            claims.append(claim)
        except Exception as e:
            failures.append({
                "category": "claim_verification_error",
                "message": f"Failed to verify claim: {str(e)}",
                "retryable": False,
                "details": {"claim_data": claim_data},
            })

    for uc in parsed_response.get("unverified_claims", []):
        failures.append({
            "category": "unverified_claim",
            "message": f"Claim could not be verified: {uc}",
            "retryable": False,
            "details": {"unverified_claim": uc},
        })

    return claims, failures, numeric_validations


def _check_numbers(
    text: str,
    chunk_ids: List[str],
    context: GenerationContext,
    location: str,
) -> List[Dict[str, Any]]:
    """Look up every number in text in the cited chunks, their metadata, or the question."""
    sources = []
    for cid, chunk, meta in zip(context.chunk_ids, context.chunks, context.chunk_metadata):
        if cid in chunk_ids:
            sources.append(chunk)
            sources.extend(
                str(meta[k]) for k in ("version", "effective_from", "effective_until")
                if meta.get(k)
            )
    supported = source_number_keys("\n".join(sources))
    asked = source_number_keys(context.query)
    return [
        {
            "value": raw,
            "location": location,
            "chunk_ids": chunk_ids,
            "status": (
                "supported" if key in supported
                else "from_question" if key in asked
                else "unsupported"
            ),
        }
        for raw, key in extract_numbers(text)
    ]


def _verify_quoted_span(
    claim: ClaimVerificationResult,
    chunks: List[str],
    chunk_ids: List[str],
) -> bool:
    """Verify the whole quoted_span exists verbatim in a retrieved chunk.

    Case, whitespace, curly quotes, and leading or trailing punctuation are
    ignored. If the cited chunk_id is wrong but the span exists in another
    retrieved chunk, correct claim.chunk_id to that chunk.
    """
    def norm(s):
        s = s.translate(str.maketrans("“”‘’", "\"\"''"))
        return re.sub(r"\s+", " ", s).strip().lower()

    span = norm(claim.quoted_span).strip(" \"'.,;:…")
    # A stray word matches almost any chunk and proves nothing.
    if len([w for w in re.findall(r"\w+", span) if w not in STOP_WORDS]) < 2:
        raise ValueError(f"Quoted span is too short to support a claim: '{span}'")

    pattern = re.compile(r"(?<!\w)" + re.escape(span) + r"(?!\w)")
    ordered = sorted(zip(chunk_ids, chunks), key=lambda c: c[0] != claim.chunk_id)
    for cid, text in ordered:
        if pattern.search(norm(text)):
            claim.chunk_id = cid
            return True

    raise ValueError(f"Quoted span not found in any retrieved chunk: '{span[:100]}'")


def _build_refusal_result(
    trace_id: str,
    query: str,
    sub_questions: List[SubQuestion],
    retrieval_response: FilteredRetrievalResponse,
    refusal_category: RefusalCategory,
    budget: ExecutionBudget,
    trace_chunks: List[Dict[str, Any]],
    trace_failures: List[Dict[str, Any]],
    final_confidence: float = 0.0,
    claims: Optional[List[ClaimVerificationResult]] = None,
    numeric_validations: Optional[List[Dict[str, Any]]] = None,
    llm_response: Optional[LLMResponse] = None,
) -> Tuple[GenerationResult, TraceRecord]:
    """Build a refusal result with trace."""
    refusal_response = _build_refusal_response(refusal_category, trace_id)
    claim_dicts = [_claim_to_dict(c) for c in claims or []]

    trace = TraceRecord(
        trace_id=trace_id,
        query_text=query,
        sub_questions=[sq.question for sq in sub_questions],
        chunk_results=trace_chunks,
        claims=claim_dicts,
        confidence_inputs={
            "retrieval_relevance": retrieval_response.retrieval_relevance.score,
            "evidence_sufficiency": retrieval_response.evidence_sufficiency.score,
            "claim_verifications": claim_dicts,
            "authority_flags": retrieval_response.authority_flags,
        },
        final_confidence=final_confidence,
        outcome=Outcome(f"refused_{refusal_category.value}"),
        refusal_category=refusal_category,
        execution_budget=budget.to_dict(),
        provider=llm_response.provider if llm_response else "mock",
        model=llm_response.model if llm_response else "retrieval_pipeline_v1",
        retries=budget.retries,
        failures=trace_failures,
        latency_ms=int(budget.wall_time_ms),
        numeric_validations=numeric_validations or [],
    )

    result = GenerationResult(
        answer=None,
        claims=[],
        refusal={
            "refusal_category": refusal_category.value,
            "reason": refusal_response.reason,
            "trace_id": trace_id,
        },
        confidence=final_confidence,
        trace_id=trace_id,
        verification_failures=trace_failures,
    )
    return result, trace


def _claim_to_dict(claim: ClaimVerificationResult) -> Dict[str, Any]:
    """Convert ClaimVerificationResult to dict for trace."""
    return {
        "claim_text": claim.claim_text,
        "is_valid": claim.is_valid,
        "confidence": claim.confidence,
        "quoted_span": claim.quoted_span,
        "chunk_id": claim.chunk_id,
        "verification_notes": claim.verification_notes,
    }


# ============================================================
# Full Pipeline Integration
# ============================================================

async def run_full_pipeline(
    session,
    query: str,
    k: int = 5,
    query_context: Optional[Dict[str, Any]] = None,
    budget: Optional[ExecutionBudget] = None,
    provider: Optional[LLMProvider] = None,
) -> Tuple[Dict[str, Any], TraceRecord]:
    """Run the complete pipeline: retrieval + generation."""
    if budget is None:
        budget = ExecutionBudget()
    budget.start_wall_timer()

    retrieval_response, retrieval_trace = await run_retrieval_pipeline(
        session=session,
        query=query,
        k=k,
        query_context=query_context,
        budget=budget,
    )

    if retrieval_response.trace_id and retrieval_trace.outcome != Outcome.ANSWERED:
        return _build_query_response_from_trace(retrieval_trace), retrieval_trace

    sub_questions = [
        SubQuestion(question=sq, focus="general")
        for sq in retrieval_trace.sub_questions
    ]
    generation_result, generation_trace = await run_generation_phase(
        retrieval_response=retrieval_response,
        query=query,
        sub_questions=sub_questions,
        query_context=query_context,
        budget=budget,
        provider=provider,
    )

    merged_trace = _merge_traces(retrieval_trace, generation_trace)
    query_response = _build_query_response(generation_result, merged_trace)
    return query_response, merged_trace


def _merge_traces(retrieval_trace: TraceRecord, generation_trace: TraceRecord) -> TraceRecord:
    """Merge retrieval and generation traces."""
    return TraceRecord(
        trace_id=generation_trace.trace_id,
        timestamp=generation_trace.timestamp,
        query_text=generation_trace.query_text,
        sub_questions=generation_trace.sub_questions,
        chunk_results=retrieval_trace.chunk_results + generation_trace.chunk_results,
        claims=generation_trace.claims,
        confidence_inputs={
            **retrieval_trace.confidence_inputs, **generation_trace.confidence_inputs
        },
        final_confidence=generation_trace.final_confidence,
        outcome=generation_trace.outcome,
        refusal_category=generation_trace.refusal_category,
        execution_budget=generation_trace.execution_budget,
        provider=generation_trace.provider,
        model=generation_trace.model,
        retries=generation_trace.retries,
        failures=retrieval_trace.failures + generation_trace.failures,
        latency_ms=generation_trace.latency_ms,
        numeric_validations=generation_trace.numeric_validations,
    )


def _build_query_response(
    generation_result: GenerationResult,
    trace: TraceRecord,
) -> Dict[str, Any]:
    """Build QueryResponse from generation result."""
    if generation_result.refusal:
        refusal = RefusalResponse(
            refusal_category=RefusalCategory(generation_result.refusal["refusal_category"]),
            reason=generation_result.refusal["reason"],
            trace_id=generation_result.refusal["trace_id"],
        )
        return QueryResponse(
            answer=None,
            refusal=refusal,
            trace_record=trace,
            confidence=generation_result.confidence,
        ).model_dump()

    return QueryResponse(
        answer=generation_result.answer,
        refusal=None,
        trace_record=trace,
        confidence=generation_result.confidence,
    ).model_dump()


def _build_query_response_from_trace(trace: TraceRecord) -> Dict[str, Any]:
    """Build QueryResponse from a refusal trace."""
    if trace.refusal_category:
        refusal = RefusalResponse(
            refusal_category=trace.refusal_category,
            reason=DEFAULT_REFUSAL_MESSAGES.get(trace.refusal_category, "Unable to answer"),
            trace_id=trace.trace_id,
        )
        return QueryResponse(
            answer=None,
            refusal=refusal,
            trace_record=trace,
            confidence=trace.final_confidence,
        ).model_dump()

    return QueryResponse(
        answer="No answer generated",
        refusal=None,
        trace_record=trace,
        confidence=trace.final_confidence,
    ).model_dump()
