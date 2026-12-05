"""Google Gemini provider implementation using google-genai SDK."""
import logging
import asyncio
import json
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import AsyncIterator, Optional
from google import genai
from google.genai import types
from google.genai import errors

from app.core.config import settings
from app.llm.base import (
    BaseLLMProvider,
    GenerationEvent,
    GenerationOutcome,
    GenerationResult,
    GenerationTerminal,
    GenerationUsage,
    TextDelta,
)
from app.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMProviderError,
    LLMQuotaError,
    LLMTimeoutError,
)

logger = logging.getLogger(__name__)

_POLICY_BLOCKED_REASONS = frozenset({
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
    "IMAGE_RECITATION",
})


def _retry_delay_seconds(err: Exception) -> float | None:
    """Read explicit retry guidance from Google error details or Retry-After."""
    response = getattr(err, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        value = headers.get("Retry-After") or headers.get("retry-after")
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            try:
                retry_at = parsedate_to_datetime(str(value))
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
    raw_details = getattr(err, "details", None)
    if raw_details is not None:
        def find(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    normalized = str(key).lower().replace("_", "").replace("-", "")
                    if normalized in {"retrydelay", "retryafter", "retrydelayseconds", "retryafterseconds"}:
                        if isinstance(item, (int, float)):
                            return max(0.0, float(item))
                        if isinstance(item, str):
                            match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|seconds?)?\s*", item, re.I)
                            if match:
                                value = float(match.group(1))
                                return value / 1000 if (match.group(2) or "s").lower() == "ms" else value
                    result = find(item)
                    if result is not None:
                        return result
            elif isinstance(value, (list, tuple)):
                for item in value:
                    result = find(item)
                    if result is not None:
                        return result
            return None
        delay = find(raw_details)
        if delay is not None:
            return delay
    message = str(getattr(err, "message", None) or "")
    match = re.search(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*(ms|s|sec|secs|seconds?)?", message, re.I)
    if match:
        value = float(match.group(1))
        return value / 1000 if (match.group(2) or "s").lower() == "ms" else value
    return None


def _is_daily_quota(err: Exception) -> bool:
    message = str(getattr(err, "message", None) or "").lower()
    try:
        detail_text = json.dumps(getattr(err, "details", None), ensure_ascii=True, default=str).lower()
    except (TypeError, ValueError):
        detail_text = ""
    text = f"{message} {detail_text}"
    markers = ("daily quota", "per day", "per-day", "per_day", "per 24 hours", "per24hours",
               "requestsperday", "tokensperday", "daily_limit", "daily limit")
    return any(marker in text for marker in markers)


class GeminiProvider(BaseLLMProvider):
    """Production LLM provider for Google Gemini models via official SDK."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        thinking_level: Optional[str] = None,
    ):
        resolved_key = api_key or settings.GEMINI_API_KEY
        if not resolved_key or not resolved_key.strip():
            raise LLMConfigurationError(
                "Gemini API key is not configured. Set GEMINI_API_KEY in your environment or backend/.env."
            )
        self.api_key = resolved_key.strip()
        self.model_name = model_name or settings.GEMINI_MODEL
        self.max_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else settings.LLM_MAX_OUTPUT_TOKENS
        )
        self.thinking_level = thinking_level or settings.GEMINI_THINKING_LEVEL

        # Reuse single client across requests (avoids recreating heavyweight client per request)
        self._client = genai.Client(api_key=self.api_key)

    def _build_config(
        self,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> types.GenerateContentConfig:
        """Assembles types.GenerateContentConfig from instance settings and overrides."""
        max_output_tokens = kwargs.get("max_output_tokens", self.max_output_tokens)

        return types.GenerateContentConfig(
            max_output_tokens=max_output_tokens,
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level),
            system_instruction=system_instruction,
        )

    def _diagnostic(self, err: Exception) -> dict:
        """Return safe SDK diagnostics without including client credentials."""
        code = getattr(err, "code", None)
        response = getattr(err, "response", None)
        if not isinstance(code, int):
            code = getattr(response, "status_code", None)
        http_status = code if isinstance(code, int) and 100 <= code <= 599 else None
        provider_status = getattr(err, "status", None)
        provider_message = getattr(err, "message", None) or str(err)
        if self.api_key:
            provider_message = str(provider_message).replace(self.api_key, "[REDACTED]")
        normalized_status = str(provider_status or "").upper()
        error_class = type(err).__name__
        daily_quota = _is_daily_quota(err)
        if daily_quota:
            classification, retryable, quota_scope = "daily_quota", False, "daily"
        elif http_status == 429 or normalized_status in {"RESOURCE_EXHAUSTED", "QUOTA_EXCEEDED"}:
            classification, retryable = "quota", True
            quota_scope = "unknown"
        elif http_status in {408, 504} or isinstance(err, TimeoutError) \
                or normalized_status == "DEADLINE_EXCEEDED":
            classification, retryable = "timeout", True
            quota_scope = None
        elif ((http_status is not None and http_status >= 500) or error_class == "ServerError"
              or normalized_status in {"INTERNAL", "UNAVAILABLE"}):
            classification, retryable = "server_error", True
            quota_scope = None
        elif http_status in {401, 403}:
            classification, retryable = "authentication", False
            quota_scope = None
        elif http_status is not None and 400 <= http_status < 500:
            classification, retryable = "client_error", False
            quota_scope = None
        else:
            classification, retryable = "unknown", False
            quota_scope = None
        return {"exception_class": error_class, "http_status": http_status,
                "provider_status": provider_status, "provider_message": str(provider_message),
                "classification": classification, "retryable": retryable,
                "retry_delay_seconds": _retry_delay_seconds(err), "quota_scope": quota_scope}

    def _log_failure(self, operation: str, err: Exception) -> None:
        diagnostic = self._diagnostic(err)
        logger.error(
            "Gemini %s failed: exception=%s http_status=%s provider_status=%s classification=%s retryable=%s message=%s",
            operation, diagnostic["exception_class"], diagnostic["http_status"],
            diagnostic["provider_status"], diagnostic["classification"],
            diagnostic["retryable"], diagnostic["provider_message"],
        )

    def _map_error(self, err: Exception) -> Exception:
        """Map SDK errors while retaining safe, actionable provider diagnostics."""
        diagnostic = self._diagnostic(err)
        details = {"provider": "google-genai", **diagnostic}
        if isinstance(err, errors.APIError):
            code = diagnostic["http_status"]
            msg = diagnostic["provider_message"]
            if code in (401, 403):
                return LLMAuthenticationError(
                    f"Gemini authentication failed: {msg}", details=details
                )
            if diagnostic["classification"] == "quota":
                return LLMQuotaError(
                    f"Gemini rate limit or quota exceeded: {msg}", details=details
                )
            return LLMProviderError(
                f"Gemini API error ({code} {diagnostic['provider_status']}): {msg}", details=details
            )
        if isinstance(err, TimeoutError):
            return LLMTimeoutError(f"Gemini request timed out: {diagnostic['provider_message']}", details=details)
        return LLMProviderError(f"Gemini generation error: {diagnostic['provider_message']}", details=details)

    async def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Synchronously or asynchronously produces non-streamed text completion."""
        response = await self._generate_response(prompt, system_instruction, **kwargs)
        return response.text or ""

    async def generate_with_metadata(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> GenerationResult:
        """Generate text while preserving Gemini's candidate finish reason."""
        response = await self._generate_response(prompt, system_instruction, **kwargs)
        candidates = getattr(response, "candidates", None) or []
        finish_reason = getattr(candidates[0], "finish_reason", None) if candidates else None
        if finish_reason is None:
            reason_name = "MISSING_CANDIDATE" if not candidates else "MISSING_FINISH_REASON"
        else:
            reason_name = getattr(finish_reason, "name", None) or str(finish_reason).rsplit(".", 1)[-1]
            reason_name = str(reason_name).upper()
        usage = getattr(response, "usage_metadata", None)
        try:
            text = response.text or ""
        except Exception as exc:
            # Some blocked/empty candidate responses raise when the SDK's
            # convenience text property is accessed. Keep the finish reason
            # and usage metadata available to the summary diagnostics.
            logger.warning(
                "Gemini response text unavailable exception=%s finish_reason=%s candidate_count=%d",
                type(exc).__name__, reason_name, len(candidates),
            )
            text = ""
        return GenerationResult(
            text=text,
            completed=reason_name == "STOP",
            finish_reason=reason_name,
            candidate_count=len(candidates),
            input_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
            total_tokens=getattr(usage, "total_token_count", None),
            thoughts_tokens=getattr(usage, "thoughts_token_count", None),
            model_version=getattr(response, "model_version", None),
            response_id=getattr(response, "response_id", None),
            generation_status=self._classify_finish(reason_name, bool(candidates)),
        )

    @staticmethod
    def _classify_finish(reason_name: str | None, has_candidate: bool) -> str:
        if not has_candidate:
            return "unverified"
        if reason_name == "STOP":
            return "completed"
        if reason_name == "MAX_TOKENS":
            return "incomplete"
        if reason_name in _POLICY_BLOCKED_REASONS:
            return "blocked"
        return "unverified"

    @staticmethod
    def _normalize_reason(reason) -> str | None:
        if reason is None:
            return None
        value = getattr(reason, "name", None) or str(reason).rsplit(".", 1)[-1]
        return str(value).upper()

    def _event_failure(self, exc: Exception) -> GenerationTerminal:
        """Build a failed event without exposing provider messages or output."""
        mapped = exc
        try:
            mapped = self._map_error(exc)
            error_type = type(mapped).__name__
        except Exception:
            error_type = type(exc).__name__
        if not error_type.isidentifier():
            error_type = "ProviderError"

        error_code = getattr(exc, "code", None)
        response = getattr(exc, "response", None)
        if not isinstance(error_code, int):
            error_code = getattr(response, "status_code", None)
        if not isinstance(error_code, int):
            try:
                error_code = self._diagnostic(exc).get("http_status")
            except Exception:
                error_code = None
        if not isinstance(error_code, int):
            details = getattr(mapped, "details", None)
            if isinstance(details, dict):
                error_code = details.get("http_status")
        if not isinstance(error_code, int) or not 100 <= error_code <= 599:
            error_code = None
        return GenerationTerminal(
            status=GenerationOutcome.FAILED,
            error_type=error_type,
            error_code=error_code,
        )

    async def generate_events(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterator[GenerationEvent]:
        """Yield Gemini text and one terminal event as the SDK stream progresses."""
        iterator = None
        close_target = None
        terminal = None
        cancelled = False
        consumer_closing = False
        try:
            config = self._build_config(system_instruction=system_instruction, **kwargs)
            finish_reason = None
            prompt_block_reason = None
            candidate_count = None
            usage = None
            model_version = None
            response_id = None
            has_candidate = False

            async with asyncio.timeout(settings.LLM_STREAMING_TIMEOUT_SECONDS):
                stream = await self._client.aio.models.generate_content_stream(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                iterator = stream.__aiter__()
                close_target = (
                    iterator if callable(getattr(iterator, "aclose", None)) else stream
                )

                async for response in iterator:
                    # Prompt feedback is present on the first response when the
                    # prompt is blocked and no candidates were generated.
                    prompt_feedback = getattr(response, "prompt_feedback", None)
                    block_reason = self._normalize_reason(
                        getattr(prompt_feedback, "block_reason", None)
                    ) if prompt_feedback is not None else None
                    if block_reason and block_reason != "BLOCKED_REASON_UNSPECIFIED":
                        prompt_block_reason = block_reason

                    candidates = getattr(response, "candidates", None)
                    if candidates is not None:
                        candidate_count = len(candidates)
                    if candidates:
                        has_candidate = True
                        candidate_reason = getattr(candidates[0], "finish_reason", None)
                        normalized_finish = self._normalize_reason(candidate_reason)
                        if normalized_finish and normalized_finish != "FINISH_REASON_UNSPECIFIED":
                            finish_reason = normalized_finish

                    usage_snapshot = getattr(response, "usage_metadata", None)
                    if usage_snapshot is not None:
                        usage = GenerationUsage(
                            input_tokens=getattr(usage_snapshot, "prompt_token_count", None),
                            output_tokens=getattr(usage_snapshot, "candidates_token_count", None),
                            total_tokens=getattr(usage_snapshot, "total_token_count", None),
                            thoughts_tokens=getattr(usage_snapshot, "thoughts_token_count", None),
                        )

                    model_version = getattr(response, "model_version", None) or model_version
                    response_id = getattr(response, "response_id", None) or response_id

                    # The SDK's response.text concatenates eligible text parts
                    # from the first candidate and omits thought/non-text parts.
                    # Blocked responses can raise when accessing .text; retain
                    # the authoritative blocked finish metadata instead of
                    # downgrading the outcome to a generic failure.
                    try:
                        text = response.text
                    except Exception:
                        if prompt_block_reason is not None or finish_reason in _POLICY_BLOCKED_REASONS:
                            logger.debug(
                                "Gemini event chunk text unavailable for blocked response finish_reason=%s prompt_block_reason=%s",
                                finish_reason,
                                prompt_block_reason,
                            )
                            text = None
                        else:
                            raise
                    if text:
                        yield TextDelta(text=text)

            if prompt_block_reason is not None:
                outcome = GenerationOutcome.BLOCKED
                # GenerationTerminal has no separate prompt-feedback field;
                # preserve the prompt block reason in its supported slot.
                finish_reason = prompt_block_reason
            elif finish_reason == "STOP" and has_candidate:
                outcome = GenerationOutcome.COMPLETED
            elif finish_reason == "MAX_TOKENS":
                outcome = GenerationOutcome.INCOMPLETE
            elif finish_reason in _POLICY_BLOCKED_REASONS:
                outcome = GenerationOutcome.BLOCKED
            else:
                outcome = GenerationOutcome.UNVERIFIED

            terminal = GenerationTerminal(
                status=outcome,
                finish_reason=finish_reason,
                candidate_count=candidate_count,
                usage=usage,
                model_version=model_version,
                response_id=response_id,
            )
        except asyncio.CancelledError:
            cancelled = True
            raise
        except GeneratorExit:
            consumer_closing = True
            raise
        except Exception as exc:
            terminal = self._event_failure(exc)
        finally:
            if close_target is not None:
                try:
                    close = getattr(close_target, "aclose", None)
                    if callable(close):
                        await close()
                except asyncio.CancelledError:
                    # Cancellation during cleanup takes precedence over any
                    # terminal that has not yet been yielded.
                    raise
                except Exception as cleanup_error:
                    # Keep an existing provider failure or cancellation as
                    # the primary result. A cleanup failure after otherwise
                    # normal completion must never leave a success terminal.
                    if cancelled or consumer_closing or (
                        terminal is not None
                        and terminal.status == GenerationOutcome.FAILED
                    ):
                        pass
                    else:
                        terminal = self._event_failure(cleanup_error)

        if terminal is not None:
            yield terminal

    @staticmethod
    def _is_stream_interruption(exc: Exception, diagnostic: dict) -> bool:
        class_names = {cls.__name__ for cls in type(exc).__mro__}
        network_or_timeout = {
            "TimeoutError", "TimeoutException", "ReadTimeout", "ConnectTimeout",
            "WriteTimeout", "PoolTimeout", "ConnectionError", "ConnectionResetError",
            "NetworkError", "RequestError", "ReadError", "WriteError", "ConnectError",
            "RemoteProtocolError",
        }
        return (
            diagnostic.get("classification") == "timeout"
            or bool(class_names & network_or_timeout)
            or diagnostic.get("provider_status") == "UNAVAILABLE"
        )

    async def generate_stream_with_metadata(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> GenerationResult:
        """Consume Gemini's response stream while retaining final metadata and partial text."""
        config = self._build_config(system_instruction=system_instruction, **kwargs)
        started = time.perf_counter()
        text_parts: list[str] = []
        first_token_ms = None
        finish_reason = None
        prompt_block_reason = None
        candidate_count = None
        input_tokens = output_tokens = thoughts_tokens = total_tokens = None
        model_version = response_id = None
        has_candidate = False
        try:
            async with asyncio.timeout(settings.LLM_STREAMING_TIMEOUT_SECONDS):
                stream = await self._client.aio.models.generate_content_stream(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                async for chunk in stream:
                    prompt_feedback = getattr(chunk, "prompt_feedback", None)
                    block_reason = self._normalize_reason(
                        getattr(prompt_feedback, "block_reason", None)
                    ) if prompt_feedback is not None else None
                    if block_reason and block_reason != "BLOCKED_REASON_UNSPECIFIED":
                        prompt_block_reason = block_reason
                    candidates = getattr(chunk, "candidates", None) or []
                    if candidates:
                        has_candidate = True
                        candidate_count = len(candidates)
                        candidate_reason = getattr(candidates[0], "finish_reason", None)
                        normalized_finish = self._normalize_reason(candidate_reason)
                        if normalized_finish and normalized_finish != "FINISH_REASON_UNSPECIFIED":
                            finish_reason = normalized_finish
                    usage = getattr(chunk, "usage_metadata", None)
                    if usage is not None:
                        input_tokens = getattr(usage, "prompt_token_count", input_tokens)
                        output_tokens = getattr(usage, "candidates_token_count", output_tokens)
                        thoughts_tokens = getattr(usage, "thoughts_token_count", thoughts_tokens)
                        total_tokens = getattr(usage, "total_token_count", total_tokens)
                    model_version = getattr(chunk, "model_version", None) or model_version
                    response_id = getattr(chunk, "response_id", None) or response_id
                    try:
                        text_chunk = chunk.text
                    except Exception as text_error:
                        # Blocked/empty candidates can make the SDK convenience
                        # property raise; candidate metadata remains authoritative.
                        logger.debug("Gemini stream chunk text unavailable (%s)", type(text_error).__name__)
                        text_chunk = None
                    if text_chunk:
                        if first_token_ms is None:
                            first_token_ms = (time.perf_counter() - started) * 1000
                        text_parts.append(text_chunk)
            if prompt_block_reason is not None:
                status = "blocked"
                finish_reason = prompt_block_reason
            else:
                status = self._classify_finish(finish_reason, has_candidate)
            return GenerationResult(
                text="".join(text_parts), finish_reason=finish_reason,
                candidate_count=candidate_count, input_tokens=input_tokens,
                output_tokens=output_tokens, thoughts_tokens=thoughts_tokens,
                total_tokens=total_tokens, model_version=model_version,
                response_id=response_id,
                generation_duration_ms=(time.perf_counter() - started) * 1000,
                time_to_first_token_ms=first_token_ms,
                generation_status=status,
            )
        except Exception as exc:
            diagnostic = self._diagnostic(exc)
            self._log_failure("metadata streaming generation", exc)
            classification = diagnostic["classification"]
            interrupted = self._is_stream_interruption(exc, diagnostic)
            return GenerationResult(
                text="".join(text_parts), finish_reason=finish_reason,
                candidate_count=candidate_count, input_tokens=input_tokens,
                output_tokens=output_tokens, thoughts_tokens=thoughts_tokens,
                total_tokens=total_tokens, model_version=model_version,
                response_id=response_id,
                generation_duration_ms=(time.perf_counter() - started) * 1000,
                time_to_first_token_ms=first_token_ms,
                generation_status="interrupted" if interrupted else "failed",
                error_type=diagnostic["exception_class"],
                error_classification=classification,
                http_status=diagnostic["http_status"],
            )

    async def _generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ):
        config = self._build_config(system_instruction=system_instruction, **kwargs)
        try:
            async with asyncio.timeout(settings.LLM_STREAMING_TIMEOUT_SECONDS):
                response = await self._client.aio.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
            return response
        except Exception as e:
            self._log_failure("non-streaming generation", e)
            raise self._map_error(e) from e

    async def generate_stream(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """Asynchronously streams chunks of text tokens directly from Gemini API."""
        config = self._build_config(system_instruction=system_instruction, **kwargs)
        try:
            async with asyncio.timeout(settings.LLM_STREAMING_TIMEOUT_SECONDS):
                stream = await self._client.aio.models.generate_content_stream(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                async for chunk in stream:
                    text_chunk = chunk.text
                    if text_chunk:
                        yield text_chunk
        except Exception as e:
            self._log_failure("streaming generation", e)
            raise self._map_error(e) from e

    async def generate_with_grounding(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> tuple[str, list[dict]]:
        """Non-streaming generation with Google Search grounding enabled.

        Returns:
            Tuple of (full_text, web_sources_list).
            web_sources_list is a list of dicts with keys: title, url, snippet.
        """
        config = self._build_config(system_instruction=system_instruction, **kwargs)
        # Inject google_search tool for grounding
        config = config.model_copy(
            update={"tools": [types.Tool(google_search=types.GoogleSearch())]}
        )
        try:
            async with asyncio.timeout(settings.LLM_STREAMING_TIMEOUT_SECONDS):
                response = await self._client.aio.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
            full_text = response.text or ""
            web_sources = self._extract_grounding_sources(response)
            return full_text, web_sources
        except Exception as e:
            self._log_failure("grounded generation", e)
            raise self._map_error(e) from e

    async def generate_stream_with_grounding(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterator[tuple[str, list[dict]]]:
        """Streams text tokens with Google Search grounding enabled.

        Yields tuples of (token_chunk, web_sources).
        web_sources is populated on the final chunk once grounding metadata is available;
        intermediate chunks yield an empty list.
        """
        config = self._build_config(
            system_instruction=system_instruction,
            **kwargs,
        ).model_copy(
            update={"tools": [types.Tool(google_search=types.GoogleSearch())]}
        )
        try:
            async with asyncio.timeout(settings.LLM_STREAMING_TIMEOUT_SECONDS):
                stream = await self._client.aio.models.generate_content_stream(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                last_chunk = None
                async for chunk in stream:
                    last_chunk = chunk
                    text_chunk = chunk.text
                    if text_chunk:
                        yield text_chunk, []
            # After streaming completes, extract grounding from the final chunk
            if last_chunk is not None:
                web_sources = self._extract_grounding_sources(last_chunk)
                if web_sources:
                    # Signal end-of-stream with sources via empty token + sources
                    yield "", web_sources
        except Exception as e:
            self._log_failure("grounded streaming generation", e)
            raise self._map_error(e) from e

    @staticmethod
    def _extract_grounding_sources(response_or_chunk) -> list[dict]:
        """Extracts web source metadata from Gemini grounding metadata.

        Supports both full GenerateContentResponse and streaming GenerateContentResponse chunks.
        Returns a deduplicated list of {title, url, snippet} dicts.
        """
        sources: list[dict] = []
        seen_urls: set[str] = set()

        try:
            candidates = getattr(response_or_chunk, "candidates", None) or []
            for candidate in candidates:
                grounding_meta = getattr(candidate, "grounding_metadata", None)
                if grounding_meta is None:
                    continue

                # grounding_chunks contains web search results
                grounding_chunks = getattr(grounding_meta, "grounding_chunks", None) or []
                for gc in grounding_chunks:
                    web = getattr(gc, "web", None)
                    if web is None:
                        continue
                    url = getattr(web, "uri", None) or getattr(web, "url", None) or ""
                    title = getattr(web, "title", "") or ""
                    if not url or url in seen_urls:
                        continue
                    seen_urls.add(url)
                    sources.append({"title": title, "url": url, "snippet": ""})

                # grounding_supports may have richer snippet text per support
                supports = getattr(grounding_meta, "grounding_supports", None) or []
                for support in supports:
                    text_seg = getattr(support, "segment", None)
                    snippet_text = getattr(text_seg, "text", "") if text_seg else ""
                    chunk_indices = getattr(support, "grounding_chunk_indices", []) or []
                    for ci in chunk_indices:
                        if 0 <= ci < len(sources):
                            if not sources[ci]["snippet"]:
                                sources[ci]["snippet"] = (snippet_text or "")[:300]
        except Exception as exc:
            logger.debug("Could not extract grounding sources: %s", exc)

        return sources
