"""Mock LLM provider for unit and integration testing without external API calls."""
import asyncio
from typing import AsyncIterator, List, Optional
from app.llm.base import (
    BaseLLMProvider,
    GenerationEvent,
    GenerationOutcome,
    GenerationResult,
    GenerationTerminal,
    TextDelta,
)
from app.llm.exceptions import LLMProviderError


class MockLLMProvider(BaseLLMProvider):
    """Test-double LLM provider providing deterministic generation without network calls."""

    def __init__(
        self,
        default_response: str = "This is a grounded mock response based on the document evidence. [Source 1]",
        tokens: Optional[List[str]] = None,
        simulate_error: Optional[Exception] = None,
        token_delay: float = 0.0,
        # Phase 9: web grounding support
        web_grounding_response: str = "Web-grounded answer about the topic.",
        web_grounding_tokens: Optional[List[str]] = None,
        web_grounding_sources: Optional[List[dict]] = None,
        simulate_web_grounding_error: Optional[Exception] = None,
    ):
        self.default_response = default_response
        self.tokens = (
            tokens
            if tokens is not None
            else [
                "This ",
                "is ",
                "a ",
                "grounded ",
                "mock ",
                "response ",
                "based ",
                "on ",
                "the ",
                "document ",
                "evidence. ",
                "[Source 1]",
            ]
        )
        self.simulate_error = simulate_error
        self.token_delay = token_delay

        # Phase 9: web grounding defaults
        self.web_grounding_response = web_grounding_response
        self.web_grounding_tokens = web_grounding_tokens or [
            "Web-grounded ",
            "answer ",
            "about ",
            "the ",
            "topic.",
        ]
        self.web_grounding_sources = web_grounding_sources or [
            {
                "title": "Example Web Source",
                "url": "https://example.com/article",
                "snippet": "Relevant snippet about the topic.",
            }
        ]
        self.simulate_web_grounding_error = simulate_web_grounding_error

        # Spy attributes for test inspection
        self.last_prompt: Optional[str] = None
        self.last_system_instruction: Optional[str] = None
        self.last_generate_kwargs: dict = {}
        self.last_stream_kwargs: dict = {}
        self.call_count: int = 0
        self.web_grounding_call_count: int = 0

    async def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> str:
        self.last_prompt = prompt
        self.last_system_instruction = system_instruction
        self.last_generate_kwargs = dict(kwargs)
        self.call_count += 1

        if self.simulate_error:
            raise self.simulate_error

        return self.default_response

    async def generate_with_metadata(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> GenerationResult:
        """Tests may explicitly use this deterministic double as confirmed STOP."""
        started = asyncio.get_running_loop().time()
        text = await self.generate(prompt, system_instruction, **kwargs)
        return GenerationResult(
            text=text, completed=True, finish_reason="STOP", candidate_count=1,
            generation_status="completed",
            generation_duration_ms=(asyncio.get_running_loop().time() - started) * 1000,
        )

    async def generate_stream(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        self.last_prompt = prompt
        self.last_system_instruction = system_instruction
        self.last_stream_kwargs = dict(kwargs)
        self.call_count += 1

        if self.simulate_error:
            raise self.simulate_error

        for token in self.tokens:
            if self.token_delay > 0:
                await asyncio.sleep(self.token_delay)
            yield token

    async def generate_events(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterator[GenerationEvent]:
        """Deterministic incremental event stream for C2 worker tests and local mock mode."""
        try:
            async for token in self.generate_stream(prompt, system_instruction, **kwargs):
                if token:
                    yield TextDelta(text=token)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error_type = type(exc).__name__
            if not error_type.isidentifier():
                error_type = "ProviderError"
            error_code = getattr(exc, "code", None)
            details = getattr(exc, "details", None)
            if not isinstance(error_code, int) and isinstance(details, dict):
                error_code = details.get("http_status")
            if not isinstance(error_code, int) or not 100 <= error_code <= 599:
                error_code = None
            yield GenerationTerminal(
                status=GenerationOutcome.FAILED,
                error_type=error_type,
                error_code=error_code,
            )
        else:
            yield GenerationTerminal(
                status=GenerationOutcome.COMPLETED,
                finish_reason="STOP",
                candidate_count=1,
            )

    async def generate_stream_with_metadata(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> GenerationResult:
        """A deterministic test double with an explicit normal finish outcome."""
        started = asyncio.get_running_loop().time()
        chunks = []
        try:
            async for token in self.generate_stream(prompt, system_instruction, **kwargs):
                chunks.append(token)
            return GenerationResult(
                text="".join(chunks), finish_reason="STOP", candidate_count=1,
                generation_status="completed",
                generation_duration_ms=(asyncio.get_running_loop().time() - started) * 1000,
                time_to_first_token_ms=(asyncio.get_running_loop().time() - started) * 1000 if chunks else None,
            )
        except Exception as exc:
            name = type(exc).__name__
            status = "interrupted" if name in {"LLMTimeoutError", "TimeoutError", "ConnectionError"} else "failed"
            details = getattr(exc, "details", None)
            http_status = details.get("http_status") if isinstance(details, dict) else None
            return GenerationResult(
                text="".join(chunks), generation_status=status,
                generation_duration_ms=(asyncio.get_running_loop().time() - started) * 1000,
                time_to_first_token_ms=(asyncio.get_running_loop().time() - started) * 1000 if chunks else None,
                error_type=name,
                error_classification=getattr(exc, "category", None),
                http_status=http_status if isinstance(http_status, int) else None,
            )

    async def generate_stream_with_grounding(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterator[tuple[str, list[dict]]]:
        """Phase 9: Simulates streaming generation with Google Search grounding.

        Yields (token_chunk, web_sources) tuples:
        - Intermediate yields: (token, [])
        - Final yield: ("", web_sources)
        """
        self.last_prompt = prompt
        self.last_system_instruction = system_instruction
        self.web_grounding_call_count += 1

        if self.simulate_web_grounding_error:
            raise self.simulate_web_grounding_error

        for token in self.web_grounding_tokens:
            if self.token_delay > 0:
                await asyncio.sleep(self.token_delay)
            yield token, []

        # Signal end-of-stream with sources
        if self.web_grounding_sources:
            yield "", self.web_grounding_sources
