"""Core module exports for Precedent V1."""

from app.core.budget import ExecutionBudget, BudgetViolation, BudgetRecord
from app.core.errors import (
    ProviderAuthenticationError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderModelError,
    EmbeddingError,
    InfrastructureError,
    ModelOutputValidationError,
    wrap_provider_error,
    PrecedentError,
    PROVIDER_EXCEPTION_MAP,
    map_provider_exception,
    ErrorCategory,
)
from app.core.validation import (
    validate_structured_output,
    validate_required_fields,
    validate_confidence_range,
    validate_enum_value,
)
from app.core.timeouter import TimeoutGuard, with_timeout, check_budget_or_timeout
from app.core.chunking import chunk_text, chunk_by_sentences
from app.core.confidence_scorer import (
    compute_confidence_from_retrieval,
    compute_confidence_from_generation,
    should_refuse,
    compute_authority_score,
    compute_claim_verification_score,
    ConfidenceComponents,
)
from app.core.retrieval import (
    decompose_question,
    retrieve_chunks,
    DEFAULT_REFUSAL_MESSAGES,
    _build_refusal_response,
    _should_short_circuit_to_refusal,
    DEFAULT_CONFIDENCE_THRESHOLD,
    run_retrieval_pipeline,
    filter_chunks_by_authority,
    assess_evidence_sufficiency,
    assess_retrieval_relevance,
)
from app.core.llm_provider import (
    LLMProvider,
    LLMProviderType,
    LLMMessage,
    LLMResponse,
    LLMProviderConfig,
    MockLLMProvider,
    NVIDIALLMProvider,
    OpenAILLMProvider,
    AnthropicLLMProvider,
    create_llm_provider,
    get_default_provider,
    generate_response,
)
from app.core.generation_prompts import (
    SYSTEM_PROMPT,
    EXCLUSIVITY_CLAUSE,
    GenerationContext,
    build_generation_prompt,
    validate_generation_response,
    parse_generation_response,
)
from app.core.generation import (
    GenerationResult,
    run_generation_phase,
    run_full_pipeline,
)

__all__ = [
    # Budget
    "ExecutionBudget", "BudgetViolation", "BudgetRecord",
    # Errors
    "ProviderAuthenticationError", "ProviderRateLimitError", "ProviderTimeoutError",
    "ProviderModelError", "EmbeddingError", "InfrastructureError",
    "ModelOutputValidationError", "wrap_provider_error", "PrecedentError",
    "PROVIDER_EXCEPTION_MAP", "map_provider_exception", "ErrorCategory",
    # Validation
    "validate_structured_output", "validate_required_fields",
    "validate_confidence_range", "validate_enum_value",
    # Timeouter
    "TimeoutGuard", "with_timeout", "check_budget_or_timeout",
    # Chunking
    "chunk_text", "chunk_by_sentences",
    # Confidence
    "compute_confidence_from_retrieval", "compute_confidence_from_generation",
    "should_refuse", "compute_authority_score", "compute_claim_verification_score",
    "ConfidenceComponents",
    # Retrieval
    "decompose_question", "retrieve_chunks", "DEFAULT_REFUSAL_MESSAGES",
    "_build_refusal_response", "_should_short_circuit_to_refusal",
    "DEFAULT_CONFIDENCE_THRESHOLD", "run_retrieval_pipeline",
    "filter_chunks_by_authority", "assess_evidence_sufficiency",
    "assess_retrieval_relevance",
    # LLM Provider
    "LLMProvider", "LLMProviderType", "LLMMessage", "LLMResponse",
    "LLMProviderConfig", "MockLLMProvider", "NVIDIALLMProvider",
    "OpenAILLMProvider", "AnthropicLLMProvider", "create_llm_provider",
    "get_default_provider", "generate_response",
    # Generation Prompts
    "SYSTEM_PROMPT", "EXCLUSIVITY_CLAUSE", "GenerationContext",
    "build_generation_prompt", "validate_generation_response",
    "parse_generation_response",
    # Generation
    "GenerationResult", "run_generation_phase", "run_full_pipeline",
]
