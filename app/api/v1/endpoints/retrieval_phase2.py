"""POST /retrieval/retrieve and /retrieval/query endpoints for Precedent V1."""

from __future__ import annotations

import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, status
from pydantic import BaseModel, Field
from sqlmodel import Session

from app.schemas import (
    QueryRequest,
    QueryResponse,
    RefusalResponse,
    TraceRecord,
    Outcome,
    RefusalCategory,
)
from app.core.database import get_session
from app.core.retrieval import run_retrieval_pipeline
from app.core.generation import run_full_pipeline
from app.core.budget import ExecutionBudget
from app.core.config import settings
from app.core.errors import BudgetViolation, ProviderError
from app.api.v1.endpoints.trace import store_trace

router = APIRouter(prefix="/retrieval", tags=["retrieval-phase2"])


class RetrieveRequest(BaseModel):
    """Request for retrieval endpoint."""
    query: str = Field(default="", max_length=5000)
    k: int = Field(default=5, ge=1, le=20)
    jurisdiction: Optional[str] = Field(default=None)
    department: Optional[str] = Field(default=None)
    authority_level: Optional[str] = Field(default=None)


class RetrieveResponse(BaseModel):
    """Response from retrieval endpoint."""
    chunks: list[str]
    chunk_ids: list[str]
    chunk_metadata: list[Dict[str, Any]]
    found: bool
    empty_corpus: bool
    conflict_flag: Dict[str, Any]
    ranked_ids: list[str]
    trace_id: str
    retrieval_relevance: Dict[str, Any]
    evidence_sufficiency: Dict[str, Any]
    authority_flags: Dict[str, Any]
    trace_record: Optional[TraceRecord] = None


def _verify_auth(authorization: str) -> None:
    if not authorization.startswith("Bearer ") or authorization[7:] != settings.api_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API token",
        )


def _make_budget() -> ExecutionBudget:
    return ExecutionBudget(
        max_llm_calls=settings.max_llm_calls,
        max_tokens=settings.max_tokens,
        max_retries=settings.max_retries,
        max_wall_time_ms=settings.max_wall_time_ms,
        max_estimated_cost=settings.max_estimated_cost,
    )


@router.post("/retrieve", response_model=RetrieveResponse, status_code=status.HTTP_200_OK)
async def retrieve(
    request: RetrieveRequest,
    session: Session = Depends(get_session),
    authorization: str = Header(...),
) -> RetrieveResponse:
    """Retrieve and filter policy chunks for a query."""
    _verify_auth(authorization)

    query_context = {}
    if request.jurisdiction:
        query_context["jurisdiction"] = request.jurisdiction
    if request.department:
        query_context["department"] = request.department
    if request.authority_level:
        query_context["authority_level"] = request.authority_level

    budget = _make_budget()
    try:
        filtered_response, trace = await run_retrieval_pipeline(
            session=session,
            query=request.query,
            k=request.k,
            query_context=query_context,
            budget=budget,
        )
        store_trace(trace)

        return RetrieveResponse(
            chunks=filtered_response.chunks,
            chunk_ids=filtered_response.chunk_ids,
            chunk_metadata=filtered_response.chunk_metadata,
            found=filtered_response.found,
            empty_corpus=filtered_response.empty_corpus,
            conflict_flag={
                "has_conflict": filtered_response.conflict_flag.has_conflict,
                "conflict_details": filtered_response.conflict_flag.conflict_details,
                "conflict_pairing": filtered_response.conflict_flag.conflict_pairing,
            },
            ranked_ids=filtered_response.ranked_ids,
            trace_id=filtered_response.trace_id,
            retrieval_relevance={
                "score": filtered_response.retrieval_relevance.score,
                "reason": filtered_response.retrieval_relevance.reason,
            },
            evidence_sufficiency={
                "score": filtered_response.evidence_sufficiency.score,
                "covered_sub_questions": filtered_response.evidence_sufficiency.covered_sub_questions,
                "total_sub_questions": filtered_response.evidence_sufficiency.total_sub_questions,
                "missing_sub_questions": filtered_response.evidence_sufficiency.missing_sub_questions,
            },
            authority_flags=filtered_response.authority_flags,
            trace_record=trace,
        )

    except BudgetViolation as e:
        trace_id = str(uuid.uuid4())
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": {
                    "category": "budget",
                    "retryable": False,
                    "safe_message": "Query exceeded execution budget limits",
                    "diagnostic_code": f"ERR-BUDGET-{type(e).__name__}",
                },
                "trace_id": trace_id,
                "execution_budget": budget.to_dict(),
            },
        )
    except ProviderError as e:
        trace_id = str(uuid.uuid4())
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": {
                    "category": e.category.value,
                    "retryable": e.retryable,
                    "safe_message": e.safe_message,
                    "diagnostic_code": e.diagnostic_code,
                },
                "trace_id": trace_id,
                "execution_budget": budget.to_dict(),
            },
        )


@router.post("/query", response_model=QueryResponse, status_code=status.HTTP_200_OK)
async def query(
    request: QueryRequest,
    session: Session = Depends(get_session),
    authorization: str = Header(...),
) -> QueryResponse:
    """Full query endpoint: retrieval + generation answer."""
    _verify_auth(authorization)

    query_context = request.model_dump(
        mode="json",
        include={"jurisdiction", "department", "authority_level"},
        exclude_none=True,
    )
    budget = _make_budget()
    try:
        query_response, trace = await run_full_pipeline(
            session=session,
            query=request.query,
            k=request.k,
            query_context=query_context,
            budget=budget,
        )
        store_trace(trace)
        payload = dict(query_response)
        payload["trace_record"] = trace if request.trace else None
        return QueryResponse(**payload)

    except BudgetViolation:
        return QueryResponse(
            answer=None,
            refusal=RefusalResponse(
                refusal_category=RefusalCategory.BUDGET_EXCEEDED,
                reason="Query exceeded execution budget limits",
                trace_id=str(uuid.uuid4()),
            ),
            trace_record=None,
            confidence=0.0,
        )
    except ProviderError as e:
        return QueryResponse(
            answer=None,
            refusal=RefusalResponse(
                refusal_category=RefusalCategory.PROVIDER_ERROR,
                reason=e.safe_message,
                trace_id=str(uuid.uuid4()),
            ),
            trace_record=None,
            confidence=0.0,
        )
