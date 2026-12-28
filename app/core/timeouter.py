"""Timeout guard and budget checking for Precedent V1 (FR-9, FR-10)."""

from __future__ import annotations

import asyncio
from functools import wraps
from typing import Awaitable, Callable, Optional, TypeVar

from app.core.budget import ExecutionBudget
from app.core.errors import InfrastructureError

T = TypeVar("T")


class TimeoutGuard:
    """Guard that checks both wall-clock timeout and budget limits."""

    def __init__(self, budget: ExecutionBudget):
        self.budget = budget

    def check(self) -> bool:
        return self.budget.check_all_limits()

    def assert_ok(self, operation: str) -> None:
        if not self.budget.check_wall_time_limit():
            raise InfrastructureError(
                f"Wall time limit exceeded during {operation}",
                diagnostic_code=f"ERR-TIMEOUT-{operation.upper()}",
            )
        self.budget.assert_all_limits(operation)


def with_timeout(
    timeout_ms: int,
    budget: Optional[ExecutionBudget] = None,
) -> Callable[[Callable[..., Awaitable[T]]], Callable[..., Awaitable[T]]]:
    """Decorator that adds a timeout to an async function."""
    def decorator(func: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            try:
                return await asyncio.wait_for(func(*args, **kwargs), timeout=timeout_ms / 1000.0)
            except asyncio.TimeoutError:
                raise InfrastructureError(
                    f"Operation timed out after {timeout_ms}ms",
                    diagnostic_code=f"ERR-TIMEOUT-{func.__name__.upper()}",
                )
        return wrapper
    return decorator


def check_budget_or_timeout(budget: ExecutionBudget, operation: str) -> None:
    """Check wall time and budget limits inline."""
    if not budget.check_wall_time_limit():
        raise InfrastructureError(
            f"Wall time limit exceeded during {operation}",
            diagnostic_code=f"ERR-TIMEOUT-{operation.upper()}",
        )
    budget.assert_all_limits(operation)
