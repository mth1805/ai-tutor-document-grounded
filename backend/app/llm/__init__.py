"""LLM Provider abstraction package."""
from app.llm.base import (
    BaseLLMProvider,
    GenerationEvent,
    GenerationOutcome,
    GenerationResult,
    GenerationTerminal,
    GenerationUsage,
    TextDelta,
)
from app.llm.generation_config import GenerationConfiguration, GenerationParameters
from app.llm.gemini_provider import GeminiProvider
from app.llm.mock_provider import MockLLMProvider
from app.llm.factory import get_llm_provider, set_llm_provider, reset_llm_provider
from app.llm.exceptions import (
    LLMError,
    LLMConfigurationError,
    LLMAuthenticationError,
    LLMQuotaError,
    LLMTimeoutError,
    LLMProviderError,
)

__all__ = [
    "BaseLLMProvider",
    "GenerationEvent",
    "GenerationOutcome",
    "GenerationResult",
    "GenerationTerminal",
    "GenerationUsage",
    "TextDelta",
    "GenerationConfiguration",
    "GenerationParameters",
    "GeminiProvider",
    "MockLLMProvider",
    "get_llm_provider",
    "set_llm_provider",
    "reset_llm_provider",
    "LLMError",
    "LLMConfigurationError",
    "LLMAuthenticationError",
    "LLMQuotaError",
    "LLMTimeoutError",
    "LLMProviderError",
]
