"""Base abstract class for LLM providers."""
import asyncio
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import AsyncIterator, Optional, TypeAlias


@dataclass(frozen=True)
class GenerationResult:
    """Generated text and safe operational metadata for a single model call."""

    text: str
    completed: bool = False
    finish_reason: str | None = None
    candidate_count: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    thoughts_tokens: int | None = None
    model_version: str | None = None
    response_id: str | None = None
    generation_duration_ms: float | None = None
    time_to_first_token_ms: float | None = None
    generation_status: str | None = None
    error_type: str | None = None
    error_classification: str | None = None
    http_status: int | None = None

    def __post_init__(self) -> None:
        status = self.generation_status
        if status is None:
            reason = (self.finish_reason or "").upper()
            if reason == "STOP" or (self.completed and not reason):
                status = "completed"
            elif reason == "MAX_TOKENS":
                status = "incomplete"
            elif reason in {"SAFETY", "RECITATION"}:
                status = "blocked"
            else:
                status = "unverified"
            object.__setattr__(self, "generation_status", status)
        object.__setattr__(self, "completed", status == "completed")


class GenerationOutcome(str, Enum):
    """Terminal outcome for an incremental provider generation attempt."""

    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    BLOCKED = "blocked"
    UNVERIFIED = "unverified"
    FAILED = "failed"


@dataclass(frozen=True)
class GenerationUsage:
    """Optional token usage reported by the generation provider."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    thoughts_tokens: int | None = None


@dataclass(frozen=True)
class TextDelta:
    """One provisional, non-empty text fragment from generation."""

    text: str

    def __post_init__(self) -> None:
        if not self.text:
            raise ValueError("TextDelta requires non-empty text")


@dataclass(frozen=True)
class GenerationTerminal:
    """Final status and safe metadata for one incremental generation attempt.

    A provider may report ``completed`` only after normal upstream exhaustion
    and validation of ``finish_reason == STOP``. Iterator exhaustion alone is
    never evidence of successful generation. The base legacy-stream fallback
    therefore always reports ``unverified`` on normal exhaustion. Providers
    should map ``MAX_TOKENS`` to ``incomplete``, provider-reported safety blocks
    to ``blocked``, other non-STOP finishes and missing terminal metadata to
    ``unverified``, and provider exceptions to ``failed``.
    """

    status: GenerationOutcome
    finish_reason: str | None = None
    candidate_count: int | None = None
    usage: GenerationUsage | None = None
    model_version: str | None = None
    response_id: str | None = None
    error_type: str | None = None
    error_code: int | None = None

    def __post_init__(self) -> None:
        if self.status == GenerationOutcome.COMPLETED and self.finish_reason != "STOP":
            raise ValueError("Completed generation requires finish_reason == STOP")


GenerationEvent: TypeAlias = TextDelta | GenerationTerminal


class BaseLLMProvider(ABC):
    """Abstract interface defining required methods for LLM answer generation."""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Non-streaming text generation for testing or internal synthesis."""
        pass

    async def generate_with_metadata(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> GenerationResult:
        """Legacy non-streaming providers cannot verify a normal finish reason."""
        text = await self.generate(prompt, system_instruction=system_instruction, **kwargs)
        return GenerationResult(text=text or "", generation_status="unverified")

    @abstractmethod
    async def generate_stream(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Asynchronously stream generated text tokens for real-time chat consumption."""
        pass

    async def generate_events(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterator[GenerationEvent]:
        """Yield legacy text chunks followed by a conservative terminal event.

        Providers that do not expose terminal metadata remain unverified even
        when their text iterator exhausts normally. Ordinary provider errors
        become a failed terminal containing only a safe exception type and an
        optional HTTP status code; exception messages and request data are not
        exposed. Cancellation propagates to the caller.
        """
        try:
            async for chunk in self.generate_stream(
                prompt, system_instruction=system_instruction, **kwargs
            ):
                if chunk:
                    yield TextDelta(text=chunk)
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
            yield GenerationTerminal(status=GenerationOutcome.UNVERIFIED)

    async def generate_stream_with_metadata(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> GenerationResult:
        """Buffer a legacy provider stream and conservatively report its outcome.

        Existing provider interfaces remain valid. Providers that do not expose a
        finish reason are explicitly unverified even when their iterator exhausts.
        """
        started = time.perf_counter()
        chunks: list[str] = []
        first_token_ms = None
        try:
            async for chunk in self.generate_stream(
                prompt, system_instruction=system_instruction, **kwargs
            ):
                if chunk:
                    if first_token_ms is None:
                        first_token_ms = (time.perf_counter() - started) * 1000
                    chunks.append(chunk)
            return GenerationResult(
                text="".join(chunks),
                generation_status="unverified",
                generation_duration_ms=(time.perf_counter() - started) * 1000,
                time_to_first_token_ms=first_token_ms,
            )
        except Exception as exc:
            name = type(exc).__name__
            class_names = {cls.__name__ for cls in type(exc).__mro__}
            interrupted = bool(class_names & {
                "LLMTimeoutError", "TimeoutError", "TimeoutException", "ReadTimeout", "ConnectTimeout",
                "ConnectionError", "ConnectionResetError", "NetworkError", "RequestError", "ReadError",
                "WriteError", "ConnectError", "RemoteProtocolError", "OSError",
            })
            details = getattr(exc, "details", None)
            http_status = details.get("http_status") if isinstance(details, dict) else None
            error_classification = details.get("classification") if isinstance(details, dict) else None
            return GenerationResult(
                text="".join(chunks),
                generation_status="interrupted" if interrupted else "failed",
                generation_duration_ms=(time.perf_counter() - started) * 1000,
                time_to_first_token_ms=first_token_ms,
                error_type=name,
                error_classification=error_classification if isinstance(error_classification, str) else None,
                http_status=http_status if isinstance(http_status, int) else None,
            )
