"""LLM provider abstraction for Precedent V1.

Provides a unified interface for mock, NVIDIA, OpenAI, and Anthropic providers
with consistent error handling, budget tracking, and retry logic.
"""

from __future__ import annotations

import json
import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

import httpx
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import settings
from app.core.budget import ExecutionBudget
from app.core.errors import (
    ProviderAuthenticationError,
    ProviderError,
    ProviderModelError,
    ProviderRateLimitError,
    ProviderTimeoutError,
)

logger = logging.getLogger(__name__)


class LLMProviderType(str, Enum):
    """Supported LLM provider types."""
    MOCK = "mock"
    NVIDIA = "nvidia"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"


@dataclass
class LLMMessage:
    """A message in the conversation."""
    role: str  # "system", "user", "assistant"
    content: str


@dataclass
class LLMResponse:
    """Response from an LLM provider."""
    content: str
    model: str
    provider: str
    tokens_input: int = 0
    tokens_output: int = 0
    cost: float = 0.0
    raw_response: Optional[Dict[str, Any]] = None


@dataclass
class LLMProviderConfig:
    """Configuration for an LLM provider."""
    provider_type: LLMProviderType
    model: str
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    max_tokens: int = 4096
    temperature: float = 0.1
    timeout: float = 30.0
    extra_params: Optional[Dict[str, Any]] = None


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, config: LLMProviderConfig):
        self.config = config
        self._client: Optional[httpx.AsyncClient] = None

    @abstractmethod
    async def generate(
        self,
        messages: List[LLMMessage],
        budget: Optional[ExecutionBudget] = None,
        **kwargs,
    ) -> LLMResponse:
        """Generate a response from the LLM."""
        pass

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.config.timeout)
        return self._client

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _estimate_cost(self, tokens_input: int, tokens_output: int) -> float:
        """Rough cost estimate; override in subclasses for provider pricing."""
        return (tokens_input + tokens_output) * 0.000001

    def _handle_provider_error(self, error: Exception, provider_name: str) -> ProviderError:
        """Convert provider-specific errors to Precedent errors."""
        error_msg = str(error).lower()
        if any(kw in error_msg for kw in ["unauthorized", "authentication", "invalid api key", "api key"]):
            return ProviderAuthenticationError(
                message=f"{provider_name}: {error}",
                diagnostic_code=f"ERR-{provider_name.upper()}-AUTH",
            )
        if any(kw in error_msg for kw in ["rate limit", "too many requests", "429"]):
            return ProviderRateLimitError(
                message=f"{provider_name}: {error}",
                diagnostic_code=f"ERR-{provider_name.upper()}-RATE",
            )
        if any(kw in error_msg for kw in ["timeout", "timed out", "read timeout"]):
            return ProviderTimeoutError(
                message=f"{provider_name}: {error}",
                diagnostic_code=f"ERR-{provider_name.upper()}-TIMEOUT",
            )
        return ProviderModelError(
            message=f"{provider_name}: {error}",
            diagnostic_code=f"ERR-{provider_name.upper()}-MODEL",
        )


class MockLLMProvider(LLMProvider):
    """Mock LLM provider for testing without external calls."""

    @staticmethod
    def _quote_first_chunk(prompt: str) -> Dict[str, Any]:
        """Answer with the opening words of the top chunk, cited so it verifies."""
        match = re.search(r"=== CHUNK 1 \(ID: (.+?)\) ===\n.*\nTEXT: ([^\n]+)", prompt)
        chunk_id, text = match.groups() if match else ("", "")
        quote = " ".join(text.split()[:25])
        return {
            "answer": f"Mock answer: {quote}",
            "claims": [{
                "claim_text": quote,
                "is_valid": True,
                "confidence": 0.9,
                "quoted_span": quote,
                "chunk_id": chunk_id,
            }],
            "refusal": None,
            "confidence": 0.9,
        }

    async def generate(
        self,
        messages: List[LLMMessage],
        budget: Optional[ExecutionBudget] = None,
        **kwargs,
    ) -> LLMResponse:
        if budget:
            budget.consume_llm_call(cost=0.001)

        system_prompt = next((m.content for m in messages if m.role == "system"), "")
        if "EXCLUSIVITY CLAUSE" in system_prompt:
            content = json.dumps(self._quote_first_chunk(messages[-1].content))
        else:
            content = "Mock response from Precedent LLM provider."

        return LLMResponse(
            content=content,
            model=self.config.model,
            provider=self.config.provider_type.value,
            tokens_input=100,
            tokens_output=50,
            cost=0.001,
        )


class OpenAICompatibleProvider(LLMProvider):
    """Base for OpenAI-compatible chat completion APIs (NVIDIA NIM, OpenAI)."""

    default_base_url = ""
    env_key = ""
    provider_name = ""

    def __init__(self, config: LLMProviderConfig):
        super().__init__(config)
        self.base_url = config.base_url or self.default_base_url
        self.api_key = config.api_key or os.getenv(self.env_key)

    def _get_headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _format_messages(self, messages: List[LLMMessage]) -> List[Dict[str, str]]:
        return [{"role": msg.role, "content": msg.content} for msg in messages]

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )
    async def _make_request(
        self,
        messages: List[Dict[str, str]],
        **kwargs,
    ) -> httpx.Response:
        client = await self._get_client()
        payload = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "stream": False,
            **(self.config.extra_params or {}),
            **kwargs,
        }
        response = await client.post(
            f"{self.base_url}/chat/completions",
            headers=self._get_headers(),
            json=payload,
        )
        name = self.provider_name
        if response.status_code == 401:
            raise ProviderAuthenticationError(f"Invalid {name} API key")
        if response.status_code == 429:
            raise ProviderRateLimitError(f"{name} API rate limit exceeded")
        if response.status_code >= 500:
            raise ProviderModelError(f"{name} API server error: {response.status_code}")
        if response.status_code != 200:
            raise ProviderModelError(f"{name} API error: {response.status_code} - {response.text}")
        return response

    async def generate(
        self,
        messages: List[LLMMessage],
        budget: Optional[ExecutionBudget] = None,
        **kwargs,
    ) -> LLMResponse:
        if budget:
            budget.assert_llm_calls_limit(f"{self.config.provider_type.value}_generate")

        try:
            response = await self._make_request(self._format_messages(messages), **kwargs)
            data = response.json()
            content = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage", {})
            tokens_input = usage.get("prompt_tokens", 0)
            tokens_output = usage.get("completion_tokens", 0)
            cost = self._estimate_cost(tokens_input, tokens_output)

            if budget:
                budget.consume_llm_call(
                    tokens_input=tokens_input,
                    tokens_output=tokens_output,
                    cost=cost,
                )

            return LLMResponse(
                content=content,
                model=self.config.model,
                provider=self.config.provider_type.value,
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                cost=cost,
                raw_response=data,
            )
        except ProviderError:
            raise
        except Exception as e:
            raise self._handle_provider_error(e, self.config.provider_type.value)


class NVIDIALLMProvider(OpenAICompatibleProvider):
    """NVIDIA NIM LLM provider."""
    default_base_url = "https://integrate.api.nvidia.com/v1"
    env_key = "NVIDIA_API_KEY"
    provider_name = "NVIDIA"


class OpenAILLMProvider(OpenAICompatibleProvider):
    """OpenAI LLM provider."""
    default_base_url = "https://api.openai.com/v1"
    env_key = "OPENAI_API_KEY"
    provider_name = "OpenAI"

    def _estimate_cost(self, tokens_input: int, tokens_output: int) -> float:
        if "mini" in self.config.model.lower():
            return (tokens_input * 0.00015 + tokens_output * 0.0006) / 1000
        return (tokens_input * 0.0025 + tokens_output * 0.01) / 1000


class AnthropicLLMProvider(LLMProvider):
    """Anthropic LLM provider."""

    def __init__(self, config: LLMProviderConfig):
        super().__init__(config)
        self.base_url = config.base_url or "https://api.anthropic.com/v1"
        self.api_key = config.api_key or os.getenv("ANTHROPIC_API_KEY")

    def _get_headers(self) -> Dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }

    def _estimate_cost(self, tokens_input: int, tokens_output: int) -> float:
        if "haiku" in self.config.model.lower():
            return (tokens_input * 0.00025 + tokens_output * 0.00125) / 1000
        return (tokens_input * 0.003 + tokens_output * 0.015) / 1000

    async def generate(
        self,
        messages: List[LLMMessage],
        budget: Optional[ExecutionBudget] = None,
        **kwargs,
    ) -> LLMResponse:
        if budget:
            budget.assert_llm_calls_limit("anthropic_generate")

        try:
            system_prompt = next((m.content for m in messages if m.role == "system"), "")
            user_messages = [
                {"role": m.role, "content": m.content}
                for m in messages if m.role != "system"
            ]
            payload = {
                "model": self.config.model,
                "messages": user_messages,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                **({"system": system_prompt} if system_prompt else {}),
                **(self.config.extra_params or {}),
                **kwargs,
            }
            client = await self._get_client()
            response = await client.post(
                f"{self.base_url}/messages",
                headers=self._get_headers(),
                json=payload,
            )
            if response.status_code == 401:
                raise ProviderAuthenticationError("Invalid Anthropic API key")
            if response.status_code == 429:
                raise ProviderRateLimitError("Anthropic API rate limit exceeded")
            if response.status_code != 200:
                raise ProviderModelError(
                    f"Anthropic API error: {response.status_code} - {response.text}"
                )

            data = response.json()
            content = data["content"][0]["text"] if data.get("content") else ""
            usage = data.get("usage", {})
            tokens_input = usage.get("input_tokens", 0)
            tokens_output = usage.get("output_tokens", 0)
            cost = self._estimate_cost(tokens_input, tokens_output)

            if budget:
                budget.consume_llm_call(
                    tokens_input=tokens_input,
                    tokens_output=tokens_output,
                    cost=cost,
                )

            return LLMResponse(
                content=content,
                model=self.config.model,
                provider="anthropic",
                tokens_input=tokens_input,
                tokens_output=tokens_output,
                cost=cost,
                raw_response=data,
            )
        except ProviderError:
            raise
        except Exception as e:
            raise self._handle_provider_error(e, "anthropic")


PROVIDER_CLASSES = {
    LLMProviderType.MOCK: MockLLMProvider,
    LLMProviderType.NVIDIA: NVIDIALLMProvider,
    LLMProviderType.OPENAI: OpenAILLMProvider,
    LLMProviderType.ANTHROPIC: AnthropicLLMProvider,
}


def create_llm_provider(
    provider_type: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    **kwargs,
) -> LLMProvider:
    """Create an LLM provider instance from arguments or settings."""
    provider_type = provider_type or settings.llm_provider
    defaults = {
        "nvidia": (settings.nvidia_model, settings.nvidia_api_key, settings.nvidia_base_url),
        "openai": (settings.openai_model, settings.openai_api_key, settings.openai_base_url),
        "anthropic": (settings.anthropic_model, settings.anthropic_api_key, settings.anthropic_base_url),
    }
    p_model, p_key, p_url = defaults.get(
        provider_type, (settings.llm_model, None, settings.llm_base_url)
    )

    config = LLMProviderConfig(
        provider_type=LLMProviderType(provider_type),
        model=model or p_model,
        api_key=api_key or p_key or settings.llm_api_key,
        base_url=base_url or p_url,
        max_tokens=kwargs.get("max_tokens", settings.llm_max_tokens),
        temperature=kwargs.get("temperature", settings.llm_temperature),
        timeout=kwargs.get("timeout", settings.llm_timeout),
        extra_params=kwargs.get("extra_params"),
    )
    return PROVIDER_CLASSES[config.provider_type](config)


_default_provider: Optional[LLMProvider] = None


def get_default_provider() -> LLMProvider:
    """Get the default LLM provider instance."""
    global _default_provider
    if _default_provider is None:
        _default_provider = create_llm_provider()
    return _default_provider


async def generate_response(
    messages: List[LLMMessage],
    budget: Optional[ExecutionBudget] = None,
    provider: Optional[LLMProvider] = None,
    **kwargs,
) -> LLMResponse:
    """Generate a response using the default or specified provider."""
    provider = provider or get_default_provider()
    return await provider.generate(messages, budget, **kwargs)
