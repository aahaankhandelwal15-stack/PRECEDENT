"""Validation utilities for Precedent V1 (FR-5, FR-6, FR-9)."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Type, TypeVar, Union

from pydantic import BaseModel, ValidationError

from app.core.errors import ModelOutputValidationError


T = TypeVar("T", bound=BaseModel)


def validate_structured_output(
    raw: Union[str, Dict[str, Any]],
    model_class: Type[T],
    context: str = "unknown",
) -> T:
    """Validate structured LLM output against a Pydantic model."""
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ModelOutputValidationError(
                f"Invalid JSON in {context}: {e}",
                details={"raw": raw[:500], "error": str(e)},
            )
    else:
        data = raw

    try:
        return model_class(**data)
    except ValidationError as e:
        raise ModelOutputValidationError(
            f"Validation failed for {context}: {e}",
            details={"raw": str(raw)[:500], "errors": e.errors()},
        )


def validate_required_fields(
    data: Dict[str, Any],
    required_fields: List[str],
    context: str = "unknown",
) -> None:
    """Raise if any required field is missing."""
    missing = [field for field in required_fields if field not in data]
    if missing:
        raise ModelOutputValidationError(
            f"Missing required fields in {context}: {missing}",
            details={"missing_fields": missing, "provided_fields": list(data.keys())},
        )


def validate_confidence_range(
    value: Any,
    field_name: str,
    context: str = "unknown",
) -> float:
    """Validate that a confidence value is a float in [0.0, 1.0]."""
    try:
        conf = float(value)
    except (TypeError, ValueError):
        raise ModelOutputValidationError(
            f"{field_name} must be a number in {context}",
            details={"field": field_name, "value": value, "type": type(value).__name__},
        )

    if not (0.0 <= conf <= 1.0):
        raise ModelOutputValidationError(
            f"{field_name} must be in range [0.0, 1.0] in {context}",
            details={"field": field_name, "value": conf},
        )
    return conf


def validate_enum_value(
    value: Any,
    allowed_values: List[str],
    field_name: str,
    context: str = "unknown",
) -> str:
    """Validate that a value is one of the allowed enum values."""
    if value not in allowed_values:
        raise ModelOutputValidationError(
            f"{field_name} must be one of {allowed_values} in {context}",
            details={"field": field_name, "value": value, "allowed": allowed_values},
        )
    return str(value)
