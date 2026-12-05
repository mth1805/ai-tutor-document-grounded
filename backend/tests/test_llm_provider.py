"""Unit tests for Phase 8 LLM provider abstractions."""
import asyncio
import inspect
import pytest
from unittest.mock import MagicMock
from types import SimpleNamespace
from google.genai.errors import APIError
from google.genai import types

from app.core.config import Settings, settings
from app.llm import (
    BaseLLMProvider,
    GenerationOutcome,
    GenerationTerminal,
    GenerationUsage,
    GeminiProvider,
    MockLLMProvider,
    TextDelta,
    get_llm_provider,
    set_llm_provider,
    reset_llm_provider,
    LLMConfigurationError,
    LLMAuthenticationError,
    LLMQuotaError,
    LLMProviderError,
    LLMTimeoutError,
)


@pytest.mark.asyncio
async def test_mock_llm_provider_generate():
    provider = MockLLMProvider(default_response="Mock answer [Source 1]")
    result = await provider.generate("Test question", system_instruction="Be helpful")

    assert result == "Mock answer [Source 1]"
    assert provider.last_prompt == "Test question"
    assert provider.last_system_instruction == "Be helpful"
    assert provider.call_count == 1


@pytest.mark.asyncio
async def test_mock_llm_provider_stream():
    tokens = ["Hello ", "world", "!"]
    provider = MockLLMProvider(tokens=tokens)

    streamed: list[str] = []
    async for token in provider.generate_stream("Stream prompt"):
        streamed.append(token)

    assert streamed == tokens
    assert "".join(streamed) == "Hello world!"
    assert provider.last_prompt == "Stream prompt"


@pytest.mark.asyncio
async def test_base_generate_events_emits_nonempty_deltas_then_unverified_terminal():
    class LegacyProvider(BaseLLMProvider):
        async def generate(self, prompt, system_instruction=None, **kwargs):
            return "unused"

        async def generate_stream(self, prompt, system_instruction=None, **kwargs):
            yield "Hello"
            yield ""
            yield " world"

    events = [event async for event in LegacyProvider().generate_events("prompt")]

    assert events == [
        TextDelta("Hello"),
        TextDelta(" world"),
        GenerationTerminal(status=GenerationOutcome.UNVERIFIED),
    ]
    assert all(not isinstance(event, TextDelta) or event.text for event in events)


@pytest.mark.asyncio
async def test_base_generate_events_empty_legacy_stream_is_unverified():
    class EmptyProvider(BaseLLMProvider):
        async def generate(self, prompt, system_instruction=None, **kwargs):
            return "unused"

        async def generate_stream(self, prompt, system_instruction=None, **kwargs):
            if False:
                yield "unreachable"

    events = [event async for event in EmptyProvider().generate_events("prompt")]

    assert events == [GenerationTerminal(status=GenerationOutcome.UNVERIFIED)]


@pytest.mark.asyncio
async def test_base_generate_events_provider_error_is_sanitized_failed_terminal():
    class FailingProvider(BaseLLMProvider):
        async def generate(self, prompt, system_instruction=None, **kwargs):
            return "unused"

        async def generate_stream(self, prompt, system_instruction=None, **kwargs):
            yield "partial"
            raise LLMProviderError(
                "private provider message", details={"http_status": 503}
            )

    events = [event async for event in FailingProvider().generate_events("prompt")]
    terminal = events[-1]

    assert events[0] == TextDelta("partial")
    assert terminal == GenerationTerminal(
        status=GenerationOutcome.FAILED,
        error_type="LLMProviderError",
        error_code=503,
    )
    assert "private provider message" not in repr(terminal)
    assert "partial" not in repr(terminal)


@pytest.mark.asyncio
async def test_base_generate_events_propagates_cancellation():
    class CancelledProvider(BaseLLMProvider):
        async def generate(self, prompt, system_instruction=None, **kwargs):
            return "unused"

        async def generate_stream(self, prompt, system_instruction=None, **kwargs):
            yield "partial"
            raise asyncio.CancelledError

    provider = CancelledProvider()
    events = provider.generate_events("prompt")

    assert await anext(events) == TextDelta("partial")
    with pytest.raises(asyncio.CancelledError):
        await anext(events)


def test_generation_terminal_completed_requires_stop_reason():
    with pytest.raises(ValueError, match="finish_reason == STOP"):
        GenerationTerminal(
            status=GenerationOutcome.COMPLETED,
            finish_reason="MAX_TOKENS",
        )

    assert GenerationTerminal(
        status=GenerationOutcome.COMPLETED,
        finish_reason="STOP",
    ).status == GenerationOutcome.COMPLETED


def test_existing_provider_subclasses_and_generation_signatures_remain_available():
    provider = MockLLMProvider()
    gemini = GeminiProvider(api_key="test-dummy-key")

    for instance in (provider, gemini):
        assert isinstance(instance, BaseLLMProvider)
        for method_name in (
            "generate",
            "generate_with_metadata",
            "generate_stream",
            "generate_stream_with_metadata",
        ):
            method = getattr(instance, method_name)
            assert callable(method)
            signature = inspect.signature(getattr(type(instance), method_name))
            assert tuple(signature.parameters) == (
                "self", "prompt", "system_instruction", "kwargs"
            )
            assert signature.parameters["kwargs"].kind is inspect.Parameter.VAR_KEYWORD

    assert "generate_events" in dir(provider)


@pytest.mark.asyncio
async def test_mock_llm_provider_simulated_error():
    provider = MockLLMProvider(simulate_error=LLMProviderError("Simulated failure"))

    with pytest.raises(LLMProviderError) as exc_info:
        await provider.generate("Should fail")
    assert "Simulated failure" in str(exc_info.value)

    with pytest.raises(LLMProviderError):
        async for _ in provider.generate_stream("Should fail"):
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize(("finish_reason", "expected_complete"), [
    (types.FinishReason.STOP, True),
    (types.FinishReason.MAX_TOKENS, False),
    (types.FinishReason.SAFETY, False),
    (None, False),
])
async def test_gemini_provider_preserves_candidate_completion_metadata(
    monkeypatch, finish_reason, expected_complete,
):
    provider = GeminiProvider(api_key="test-dummy-key")

    async def fake_generate_response(*args, **kwargs):
        return SimpleNamespace(
            text="generated response",
            candidates=[SimpleNamespace(finish_reason=finish_reason)],
            usage_metadata=SimpleNamespace(
                prompt_token_count=120, candidates_token_count=45, total_token_count=165,
            ),
        )

    monkeypatch.setattr(provider, "_generate_response", fake_generate_response)
    result = await provider.generate_with_metadata("summary prompt")

    assert result.text == "generated response"
    assert result.completed is expected_complete
    assert result.finish_reason == (finish_reason.name if finish_reason is not None else "MISSING_FINISH_REASON")
    assert result.candidate_count == 1
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (120, 45, 165)


@pytest.mark.asyncio
async def test_gemini_provider_reports_missing_candidate_and_missing_finish_reason(monkeypatch):
    provider = GeminiProvider(api_key="test-dummy-key")
    responses = iter([
        SimpleNamespace(text="", candidates=[], usage_metadata=None),
        SimpleNamespace(text="", candidates=[SimpleNamespace(finish_reason=None)], usage_metadata=None),
    ])

    async def fake_generate_response(*args, **kwargs):
        return next(responses)

    monkeypatch.setattr(provider, "_generate_response", fake_generate_response)
    missing_candidate = await provider.generate_with_metadata("private prompt")
    missing_finish_reason = await provider.generate_with_metadata("private prompt")

    assert missing_candidate.finish_reason == "MISSING_CANDIDATE"
    assert missing_candidate.candidate_count == 0
    assert not missing_candidate.completed
    assert missing_finish_reason.finish_reason == "MISSING_FINISH_REASON"
    assert not missing_finish_reason.completed


@pytest.mark.asyncio
@pytest.mark.parametrize(("finish", "status"), [
    (types.FinishReason.STOP, "completed"),
    (types.FinishReason.MAX_TOKENS, "incomplete"),
    (types.FinishReason.SAFETY, "blocked"),
    (types.FinishReason.RECITATION, "blocked"),
])
async def test_gemini_stream_classifies_finish_reason(finish, status):
    provider = GeminiProvider(api_key="test-dummy-key")

    class Models:
        async def generate_content_stream(self, **kwargs):
            async def chunks():
                yield SimpleNamespace(
                    text="partial answer",
                    candidates=[SimpleNamespace(finish_reason=finish)],
                )
            return chunks()

    provider._client = SimpleNamespace(aio=SimpleNamespace(models=Models()))
    result = await provider.generate_stream_with_metadata("private prompt")

    assert result.text == "partial answer"
    assert result.generation_status == status
    assert result.completed is (status == "completed")


def _install_gemini_event_stream(provider, stream):
    class Models:
        async def generate_content_stream(self, **kwargs):
            assert kwargs["model"] == provider.model_name
            assert kwargs["contents"] == "event prompt"
            assert "config" in kwargs
            return stream

    provider._client = SimpleNamespace(aio=SimpleNamespace(models=Models()))


def _event_response(
    text="",
    finish_reason=None,
    candidates_marker=True,
    **kwargs,
):
    no_candidates = kwargs.pop("no_candidates", False)
    values = {"text": text, **kwargs}
    if candidates_marker:
        candidates = [] if no_candidates else [
            SimpleNamespace(finish_reason=finish_reason)
        ]
        values["candidates"] = candidates
    return SimpleNamespace(**values)


@pytest.mark.asyncio
async def test_gemini_generate_events_yields_before_upstream_exhaustion_and_preserves_order():
    provider = GeminiProvider(api_key="test-dummy-key")
    release_stream = asyncio.Event()

    async def chunks():
        yield _event_response("first ")
        await release_stream.wait()
        yield _event_response("second", types.FinishReason.STOP)

    _install_gemini_event_stream(provider, chunks())
    events = provider.generate_events("event prompt")

    first = await anext(events)
    assert first == TextDelta("first ")
    assert not release_stream.is_set()

    release_stream.set()
    remaining = [event async for event in events]
    assert remaining == [
        TextDelta("second"),
        GenerationTerminal(
            status=GenerationOutcome.COMPLETED,
            finish_reason="STOP",
            candidate_count=1,
        ),
    ]
    assert sum(isinstance(event, GenerationTerminal) for event in [first, *remaining]) == 1


@pytest.mark.asyncio
async def test_gemini_generate_events_uses_sdk_text_for_multiple_parts_and_skips_empty():
    provider = GeminiProvider(api_key="test-dummy-key")
    sdk_response = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[
            types.Part(text="one"),
            types.Part(text=" two"),
            types.Part(text="hidden thought", thought=True),
            types.Part(inline_data=types.Blob(data=b"image", mime_type="image/png")),
        ]), finish_reason=types.FinishReason.STOP)]
    )
    empty_response = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text="")]))]
    )

    async def chunks():
        yield empty_response
        yield sdk_response

    _install_gemini_event_stream(provider, chunks())
    events = [event async for event in provider.generate_events("event prompt")]

    assert events == [
        TextDelta("one two"),
        GenerationTerminal(
            status=GenerationOutcome.COMPLETED,
            finish_reason="STOP",
            candidate_count=1,
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("finish", "expected"), [
    (types.FinishReason.STOP, GenerationOutcome.COMPLETED),
    (types.FinishReason.MAX_TOKENS, GenerationOutcome.INCOMPLETE),
    (types.FinishReason.SAFETY, GenerationOutcome.BLOCKED),
    (types.FinishReason.RECITATION, GenerationOutcome.BLOCKED),
    (types.FinishReason.BLOCKLIST, GenerationOutcome.BLOCKED),
    ("FUTURE_UNKNOWN_REASON", GenerationOutcome.UNVERIFIED),
])
async def test_gemini_generate_events_classifies_finished_candidates(finish, expected):
    provider = GeminiProvider(api_key="test-dummy-key")

    async def chunks():
        yield _event_response("answer", finish)

    _install_gemini_event_stream(provider, chunks())
    events = [event async for event in provider.generate_events("event prompt")]
    terminal = events[-1]

    assert isinstance(terminal, GenerationTerminal)
    assert terminal.status == expected
    assert terminal.finish_reason == GeminiProvider._normalize_reason(finish)
    assert terminal.status != GenerationOutcome.COMPLETED or terminal.finish_reason == "STOP"


@pytest.mark.asyncio
async def test_gemini_generate_events_stop_followed_by_error_is_failed():
    provider = GeminiProvider(api_key="test-dummy-key")

    async def chunks():
        yield _event_response("provisional", types.FinishReason.STOP)
        raise ConnectionError("private transport detail")

    _install_gemini_event_stream(provider, chunks())
    events = [event async for event in provider.generate_events("event prompt")]

    assert events[0] == TextDelta("provisional")
    assert events[-1].status == GenerationOutcome.FAILED
    assert events[-1].finish_reason is None
    assert "private transport detail" not in repr(events[-1])
    assert "provisional" not in repr(events[-1])
    assert sum(isinstance(event, GenerationTerminal) for event in events) == 1


@pytest.mark.asyncio
async def test_gemini_generate_events_prompt_safety_block_without_candidates_is_blocked():
    provider = GeminiProvider(api_key="test-dummy-key")

    async def chunks():
        yield SimpleNamespace(
            candidates=None,
            prompt_feedback=SimpleNamespace(block_reason=types.BlockedReason.SAFETY),
            text=None,
        )

    _install_gemini_event_stream(provider, chunks())
    events = [event async for event in provider.generate_events("event prompt")]

    assert events == [GenerationTerminal(
        status=GenerationOutcome.BLOCKED,
        finish_reason="SAFETY",
        candidate_count=None,
    )]


@pytest.mark.asyncio
async def test_gemini_generate_events_empty_missing_candidate_and_missing_finish_are_unverified():
    provider = GeminiProvider(api_key="test-dummy-key")

    async def empty_stream():
        if False:
            yield None

    _install_gemini_event_stream(provider, empty_stream())
    empty = [event async for event in provider.generate_events("event prompt")]
    assert empty == [GenerationTerminal(status=GenerationOutcome.UNVERIFIED)]

    async def no_candidate():
        yield SimpleNamespace(text="text", candidates=[])

    _install_gemini_event_stream(provider, no_candidate())
    no_candidates = [event async for event in provider.generate_events("event prompt")]
    assert no_candidates[-1].status == GenerationOutcome.UNVERIFIED
    assert no_candidates[-1].candidate_count == 0

    async def no_finish():
        yield _event_response("text", None)

    _install_gemini_event_stream(provider, no_finish())
    no_reason = [event async for event in provider.generate_events("event prompt")]
    assert no_reason[-1].status == GenerationOutcome.UNVERIFIED
    assert no_reason[-1].finish_reason is None


@pytest.mark.asyncio
async def test_gemini_generate_events_retains_coherent_latest_usage_and_metadata():
    provider = GeminiProvider(api_key="test-dummy-key")

    async def chunks():
        yield _event_response(
            "one", None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=10, candidates_token_count=4,
                total_token_count=17, thoughts_token_count=3,
            ),
            model_version="model-one", response_id="response-one",
        )
        yield _event_response(
            "two", types.FinishReason.STOP,
            usage_metadata=SimpleNamespace(
                prompt_token_count=20, candidates_token_count=None,
                total_token_count=20, thoughts_token_count=None,
            ),
            model_version=None, response_id=None,
        )

    _install_gemini_event_stream(provider, chunks())
    events = [event async for event in provider.generate_events("event prompt")]
    terminal = events[-1]

    assert terminal.status == GenerationOutcome.COMPLETED
    assert terminal.usage == GenerationUsage(
        input_tokens=20, output_tokens=None, total_tokens=20, thoughts_tokens=None,
    )
    assert (terminal.model_version, terminal.response_id) == ("model-one", "response-one")


@pytest.mark.asyncio
async def test_gemini_generate_events_metadata_extraction_failure_is_failed():
    provider = GeminiProvider(api_key="test-dummy-key")

    class BadResponse:
        candidates = [SimpleNamespace(finish_reason=types.FinishReason.STOP)]
        usage_metadata = None

        @property
        def text(self):
            raise ValueError("private response detail")

    async def chunks():
        yield BadResponse()

    _install_gemini_event_stream(provider, chunks())
    events = [event async for event in provider.generate_events("event prompt")]

    assert events == [GenerationTerminal(
        status=GenerationOutcome.FAILED,
        error_type="LLMProviderError",
    )]
    assert "private response detail" not in repr(events[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_after_delta", [False, True])
async def test_gemini_generate_events_provider_failures_are_sanitized(fail_after_delta):
    provider = GeminiProvider(api_key="test-dummy-key")

    async def chunks():
        if fail_after_delta:
            yield _event_response("partial output")
        raise APIError(503, {"error": {"message": "private provider message"}})
        yield

    _install_gemini_event_stream(provider, chunks())
    events = [event async for event in provider.generate_events("event prompt")]

    terminal = events[-1]
    assert terminal.status == GenerationOutcome.FAILED
    assert terminal.error_type == "LLMProviderError"
    assert terminal.error_code == 503
    assert "private provider message" not in repr(terminal)
    assert "event prompt" not in repr(terminal)
    if fail_after_delta:
        assert events[0] == TextDelta("partial output")
        assert "partial output" not in repr(terminal)
    assert sum(isinstance(event, GenerationTerminal) for event in events) == 1


@pytest.mark.asyncio
async def test_gemini_generate_events_timeout_emits_failed_terminal(monkeypatch):
    provider = GeminiProvider(api_key="test-dummy-key")
    monkeypatch.setattr(settings, "LLM_STREAMING_TIMEOUT_SECONDS", 0.01)

    async def chunks():
        await asyncio.sleep(0.1)
        yield _event_response("late")

    _install_gemini_event_stream(provider, chunks())
    events = [event async for event in provider.generate_events("event prompt")]

    assert len(events) == 1
    assert events[0].status == GenerationOutcome.FAILED
    assert events[0].error_type == "LLMTimeoutError"


@pytest.mark.asyncio
async def test_gemini_generate_events_cancellation_propagates_and_closes_upstream():
    provider = GeminiProvider(api_key="test-dummy-key")
    started = asyncio.Event()
    closed = asyncio.Event()

    async def chunks():
        try:
            started.set()
            await asyncio.Event().wait()
            yield _event_response("unreachable")
        finally:
            closed.set()

    _install_gemini_event_stream(provider, chunks())
    events = provider.generate_events("event prompt")
    pending = asyncio.create_task(anext(events))
    await started.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert closed.is_set()


@pytest.mark.asyncio
async def test_gemini_generate_events_cleanup_error_does_not_hide_cancellation():
    provider = GeminiProvider(api_key="test-dummy-key")
    waiting = asyncio.Event()

    class CleanupFailingStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            waiting.set()
            await asyncio.Event().wait()

        async def aclose(self):
            raise RuntimeError("private cleanup failure")

    _install_gemini_event_stream(provider, CleanupFailingStream())
    events = provider.generate_events("event prompt")
    pending = asyncio.create_task(anext(events))
    await waiting.wait()
    pending.cancel()

    with pytest.raises(asyncio.CancelledError):
        await pending


@pytest.mark.asyncio
async def test_gemini_generate_events_cancellation_during_cleanup_preempts_failed_terminal():
    provider = GeminiProvider(api_key="test-dummy-key")
    cleanup_started = asyncio.Event()
    close_calls = 0
    observed_events = []

    class BlockingCleanupStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise ConnectionError("primary provider failure")

        async def aclose(self):
            nonlocal close_calls
            close_calls += 1
            cleanup_started.set()
            await asyncio.Event().wait()

    _install_gemini_event_stream(provider, BlockingCleanupStream())

    async def consume_events():
        async for event in provider.generate_events("event prompt"):
            observed_events.append(event)

    consumer = asyncio.create_task(consume_events())
    await cleanup_started.wait()
    consumer.cancel()

    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert close_calls == 1
    assert observed_events == []


@pytest.mark.asyncio
async def test_gemini_generate_events_consumer_close_cleans_up_without_terminal():
    provider = GeminiProvider(api_key="test-dummy-key")
    closed = asyncio.Event()

    async def chunks():
        try:
            yield _event_response("first")
            await asyncio.Event().wait()
        finally:
            closed.set()

    _install_gemini_event_stream(provider, chunks())
    events = provider.generate_events("event prompt")
    assert await anext(events) == TextDelta("first")
    await events.aclose()

    assert closed.is_set()


@pytest.mark.asyncio
async def test_gemini_generate_events_cleanup_error_cannot_hide_provider_error():
    provider = GeminiProvider(api_key="test-dummy-key")

    class FailingStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise ConnectionError("primary provider failure")

        async def aclose(self):
            raise RuntimeError("private cleanup failure")

    _install_gemini_event_stream(provider, FailingStream())
    events = [event async for event in provider.generate_events("event prompt")]

    assert events == [GenerationTerminal(
        status=GenerationOutcome.FAILED,
        error_type="LLMProviderError",
    )]
    assert "primary provider failure" not in repr(events[-1])
    assert "private cleanup failure" not in repr(events[-1])


@pytest.mark.asyncio
async def test_gemini_generate_events_cleanup_error_cannot_leave_completed_terminal():
    provider = GeminiProvider(api_key="test-dummy-key")

    class FailingCleanupStream:
        def __init__(self):
            self.sent = False
            self.close_count = 0

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.sent:
                raise StopAsyncIteration
            self.sent = True
            return _event_response("answer", types.FinishReason.STOP)

        async def aclose(self):
            self.close_count += 1
            raise RuntimeError("private cleanup failure")

    stream = FailingCleanupStream()
    _install_gemini_event_stream(provider, stream)
    events = [event async for event in provider.generate_events("event prompt")]

    assert events[0] == TextDelta("answer")
    assert events[-1].status == GenerationOutcome.FAILED
    assert events[-1].finish_reason is None
    assert stream.close_count == 1
    assert sum(isinstance(event, GenerationTerminal) for event in events) == 1


@pytest.mark.asyncio
async def test_gemini_stream_uses_metadata_from_final_chunk_and_keeps_no_usage_safe():
    provider = GeminiProvider(api_key="test-dummy-key")

    class Models:
        async def generate_content_stream(self, **kwargs):
            async def chunks():
                yield SimpleNamespace(text="Hello ", candidates=[], usage_metadata=None)
                yield SimpleNamespace(
                    text="world", candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=20, candidates_token_count=3,
                        thoughts_token_count=7, total_token_count=30,
                    ), model_version="model-v", response_id="response-123",
                )
            return chunks()

    provider._client = SimpleNamespace(aio=SimpleNamespace(models=Models()))
    result = await provider.generate_stream_with_metadata("private prompt")
    assert result.text == "Hello world"
    assert (result.input_tokens, result.output_tokens, result.thoughts_tokens, result.total_tokens) == (20, 3, 7, 30)
    assert (result.model_version, result.response_id) == ("model-v", "response-123")
    assert result.generation_status == "completed"

    class NoUsageModels:
        async def generate_content_stream(self, **kwargs):
            async def chunks():
                yield SimpleNamespace(text="answer", candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)])
            return chunks()

    provider._client = SimpleNamespace(aio=SimpleNamespace(models=NoUsageModels()))
    no_usage = await provider.generate_stream_with_metadata("private prompt")
    assert no_usage.text == "answer"
    assert no_usage.input_tokens is None and no_usage.total_tokens is None


@pytest.mark.asyncio
async def test_gemini_stream_without_candidate_or_finish_is_unverified():
    provider = GeminiProvider(api_key="test-dummy-key")

    class Models:
        async def generate_content_stream(self, **kwargs):
            async def chunks():
                yield SimpleNamespace(text="text but no candidate", candidates=[])
            return chunks()

    provider._client = SimpleNamespace(aio=SimpleNamespace(models=Models()))
    result = await provider.generate_stream_with_metadata("prompt")
    assert result.text == "text but no candidate"
    assert result.generation_status == "unverified"

    class MissingFinishModels:
        async def generate_content_stream(self, **kwargs):
            async def chunks():
                yield SimpleNamespace(text="candidate without finish", candidates=[SimpleNamespace(finish_reason=None)])
            return chunks()

    provider._client = SimpleNamespace(aio=SimpleNamespace(models=MissingFinishModels()))
    no_finish = await provider.generate_stream_with_metadata("prompt")
    assert no_finish.text == "candidate without finish"
    assert no_finish.candidate_count == 1
    assert no_finish.finish_reason is None
    assert no_finish.generation_status == "unverified"


@pytest.mark.asyncio
@pytest.mark.parametrize("exception", [TimeoutError("late"), ConnectionResetError("lost")])
async def test_gemini_stream_preserves_partial_text_on_timeout_or_network_error(exception):
    provider = GeminiProvider(api_key="test-dummy-key")

    class Models:
        async def generate_content_stream(self, **kwargs):
            async def chunks():
                yield SimpleNamespace(text="partial ", candidates=[])
                raise exception
            return chunks()

    provider._client = SimpleNamespace(aio=SimpleNamespace(models=Models()))
    result = await provider.generate_stream_with_metadata("private prompt")
    assert result.text == "partial "
    assert result.generation_status == "interrupted"
    assert result.error_type


@pytest.mark.asyncio
async def test_gemini_stream_timeout_before_first_chunk_is_interrupted(monkeypatch):
    provider = GeminiProvider(api_key="test-dummy-key")
    monkeypatch.setattr(settings, "LLM_STREAMING_TIMEOUT_SECONDS", 0.01)

    class Models:
        async def generate_content_stream(self, **kwargs):
            async def chunks():
                await asyncio.sleep(0.1)
                yield SimpleNamespace(text="late", candidates=[])
            return chunks()

    provider._client = SimpleNamespace(aio=SimpleNamespace(models=Models()))
    result = await provider.generate_stream_with_metadata("prompt")
    assert result.text == ""
    assert result.generation_status == "interrupted"


@pytest.mark.asyncio
async def test_gemini_stream_quota_error_is_failed_not_max_tokens():
    provider = GeminiProvider(api_key="test-dummy-key")

    class Models:
        async def generate_content_stream(self, **kwargs):
            async def chunks():
                raise APIError(429, {"error": {"message": "Quota exceeded"}})
                yield  # make this an async generator
            return chunks()

    provider._client = SimpleNamespace(aio=SimpleNamespace(models=Models()))
    result = await provider.generate_stream_with_metadata("private prompt")
    assert result.generation_status == "failed"
    assert result.finish_reason is None
    assert result.error_classification == "quota"
    assert result.http_status == 429


@pytest.mark.asyncio
async def test_legacy_stream_provider_is_unverified_and_preserves_accumulated_text():
    class LegacyProvider(BaseLLMProvider):
        async def generate(self, prompt, system_instruction=None, **kwargs):
            return "legacy"

        async def generate_stream(self, prompt, system_instruction=None, **kwargs):
            yield "legacy "
            yield "stream"

    result = await LegacyProvider().generate_stream_with_metadata("prompt")
    assert result.text == "legacy stream"
    assert result.generation_status == "unverified"
    assert result.completed is False


@pytest.mark.asyncio
async def test_gemini_generate_keeps_legacy_string_return_contract(monkeypatch):
    provider = GeminiProvider(api_key="test-dummy-key")

    async def fake_generate_response(*args, **kwargs):
        return SimpleNamespace(text="legacy response", candidates=[])

    monkeypatch.setattr(provider, "_generate_response", fake_generate_response)
    assert await provider.generate("normal RAG prompt") == "legacy response"


def test_generation_budget_and_timeout_defaults_are_separate():
    config = Settings(_env_file=None, ENVIRONMENT="test")

    assert config.CHAT_MAX_OUTPUT_TOKENS == 8192
    assert config.LLM_MAX_OUTPUT_TOKENS == 2048
    assert config.LLM_STREAMING_TIMEOUT_SECONDS == 90.0


@pytest.mark.parametrize("field,value", [
    ("CHAT_MAX_OUTPUT_TOKENS", 127),
    ("CHAT_MAX_OUTPUT_TOKENS", 8193),
    ("LLM_STREAMING_TIMEOUT_SECONDS", 0),
    ("LLM_STREAMING_TIMEOUT_SECONDS", -1),
])
def test_invalid_chat_budget_and_streaming_timeout_are_rejected(field, value):
    with pytest.raises(ValueError):
        Settings(_env_file=None, ENVIRONMENT="test", **{field: value})


@pytest.mark.asyncio
async def test_gemini_provider_applies_configured_timeout(monkeypatch):
    provider = GeminiProvider(api_key="test-dummy-key")
    monkeypatch.setattr(settings, "LLM_STREAMING_TIMEOUT_SECONDS", 0.01)

    class SlowModels:
        async def generate_content(self, **kwargs):
            await asyncio.sleep(0.1)

    provider._client = SimpleNamespace(aio=SimpleNamespace(models=SlowModels()))

    with pytest.raises(LLMTimeoutError):
        await provider._generate_response("prompt")

    class SlowStreamModels:
        async def generate_content_stream(self, **kwargs):
            async def chunks():
                await asyncio.sleep(0.1)
                yield SimpleNamespace(text="late chunk")
            return chunks()

    provider._client = SimpleNamespace(aio=SimpleNamespace(models=SlowStreamModels()))
    with pytest.raises(LLMTimeoutError):
        async for _ in provider.generate_stream("prompt"):
            pass


def test_gemini_provider_missing_api_key(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    with pytest.raises(LLMConfigurationError) as exc_info:
        GeminiProvider(api_key=None)
    assert "Gemini API key is not configured" in str(exc_info.value)


def test_gemini_provider_error_mapping():
    provider = GeminiProvider(api_key="test-dummy-key")

    # 401 Unauthorized
    err_401 = APIError(401, {"error": {"message": "Invalid API key"}})
    mapped_401 = provider._map_error(err_401)
    assert isinstance(mapped_401, LLMAuthenticationError)
    assert "authentication failed" in str(mapped_401)

    # 429 Rate Limit
    err_429 = APIError(429, {"error": {"message": "Quota exceeded"}})
    mapped_429 = provider._map_error(err_429)
    assert isinstance(mapped_429, LLMQuotaError)
    assert "rate limit" in str(mapped_429)

    # 500 Generic Error
    err_500 = APIError(500, {"error": {"message": "Internal Google server error"}})
    mapped_500 = provider._map_error(err_500)
    assert isinstance(mapped_500, LLMProviderError)
    assert "500" in str(mapped_500)


def test_gemini_provider_uses_gemini_3_thinking_config(monkeypatch):
    assert Settings.model_fields["GEMINI_MODEL"].default == "gemini-3.5-flash-lite"
    monkeypatch.setattr(settings, "GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "GEMINI_THINKING_LEVEL", "medium")
    monkeypatch.setattr(settings, "LLM_MAX_OUTPUT_TOKENS", 2048)
    provider = GeminiProvider(api_key="test-dummy-key")

    standard_config = provider._build_config(system_instruction="Be helpful")
    chat_config = provider._build_config(
        system_instruction="Be helpful",
        max_output_tokens=settings.CHAT_MAX_OUTPUT_TOKENS,
    )

    assert provider.model_name == "gemini-3.5-flash-lite"
    assert standard_config.max_output_tokens == 2048
    assert chat_config.max_output_tokens == 8192
    assert standard_config.thinking_config.thinking_level == types.ThinkingLevel.MEDIUM
    assert standard_config.system_instruction == "Be helpful"
    assert "temperature" not in standard_config.model_fields_set
    assert "top_p" not in standard_config.model_fields_set


def test_llm_factory_and_injection(monkeypatch):
    reset_llm_provider()

    # In test/development environment without key, falls back gracefully to MockLLMProvider
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    monkeypatch.setattr(settings, "ENVIRONMENT", "test")

    provider = get_llm_provider()
    assert isinstance(provider, MockLLMProvider)

    # Inject custom mock provider
    custom_mock = MockLLMProvider(default_response="Custom injection")
    set_llm_provider(custom_mock)
    assert get_llm_provider() is custom_mock

    reset_llm_provider()


@pytest.mark.asyncio
async def test_gemini_generate_events_blocked_candidate_text_exception_stays_blocked():
    """Blocked candidate where SDK response.text raises must classify as BLOCKED, not FAILED."""
    provider = GeminiProvider(api_key="test-dummy-key")

    class BlockedCandidateResponse:
        candidates = [SimpleNamespace(finish_reason=types.FinishReason.SAFETY)]
        prompt_feedback = None
        usage_metadata = None
        model_version = "gemini-3.5-flash-lite"
        response_id = "resp-blocked-1"

        @property
        def text(self):
            raise ValueError("Cannot access text on safety-blocked candidate")

    async def chunks():
        yield BlockedCandidateResponse()

    _install_gemini_event_stream(provider, chunks())
    events = [event async for event in provider.generate_events("event prompt")]

    assert events == [GenerationTerminal(
        status=GenerationOutcome.BLOCKED,
        finish_reason="SAFETY",
        candidate_count=1,
        model_version="gemini-3.5-flash-lite",
        response_id="resp-blocked-1",
    )]


@pytest.mark.asyncio
async def test_gemini_generate_events_prompt_block_text_exception_stays_blocked():
    """Prompt-level safety block where response.text raises must classify as BLOCKED, not FAILED."""
    provider = GeminiProvider(api_key="test-dummy-key")

    class PromptBlockedResponse:
        candidates = []
        prompt_feedback = SimpleNamespace(block_reason=types.BlockedReason.SAFETY)
        usage_metadata = None
        model_version = "gemini-3.5-flash-lite"
        response_id = "resp-prompt-block"

        @property
        def text(self):
            raise ValueError("No text available when prompt is blocked")

    async def chunks():
        yield PromptBlockedResponse()

    _install_gemini_event_stream(provider, chunks())
    events = [event async for event in provider.generate_events("event prompt")]

    assert events == [GenerationTerminal(
        status=GenerationOutcome.BLOCKED,
        finish_reason="SAFETY",
        candidate_count=0,
        model_version="gemini-3.5-flash-lite",
        response_id="resp-prompt-block",
    )]


@pytest.mark.asyncio
async def test_gemini_generate_events_connection_and_timeout_errors_are_sanitized():
    """Stream transport/timeout errors emit sanitized FAILED terminals with mapped error_type."""
    provider = GeminiProvider(api_key="test-dummy-key")

    async def dropped_chunks():
        yield _event_response("partial before drop", None)
        raise ConnectionResetError("secret socket peer detail")

    _install_gemini_event_stream(provider, dropped_chunks())
    events = [event async for event in provider.generate_events("event prompt")]

    assert events[0] == TextDelta("partial before drop")
    terminal = events[-1]
    assert isinstance(terminal, GenerationTerminal)
    assert terminal.status == GenerationOutcome.FAILED
    assert terminal.error_type == "LLMProviderError"
    assert "secret socket peer detail" not in repr(terminal)

    async def timed_out_chunks():
        yield _event_response("partial before timeout", None)
        raise TimeoutError("internal deadline detail")

    _install_gemini_event_stream(provider, timed_out_chunks())
    timeout_events = [event async for event in provider.generate_events("event prompt")]
    assert timeout_events[0] == TextDelta("partial before timeout")
    assert timeout_events[-1].status == GenerationOutcome.FAILED
    assert timeout_events[-1].error_type == "LLMTimeoutError"
    assert "internal deadline detail" not in repr(timeout_events[-1])


@pytest.mark.asyncio
async def test_gemini_stream_with_metadata_ignores_unspecified_and_handles_prompt_block():
    """generate_stream_with_metadata ignores FINISH_REASON_UNSPECIFIED and honors prompt blocks."""
    provider = GeminiProvider(api_key="test-dummy-key")

    async def trailing_unspecified():
        yield _event_response("part 1", types.FinishReason.MAX_TOKENS)
        yield _event_response("", types.FinishReason.FINISH_REASON_UNSPECIFIED)

    _install_gemini_event_stream(provider, trailing_unspecified())
    result = await provider.generate_stream_with_metadata("event prompt")
    assert result.generation_status == "incomplete"
    assert result.finish_reason == "MAX_TOKENS"
    assert result.text == "part 1"

    async def prompt_blocked():
        yield SimpleNamespace(
            candidates=[],
            prompt_feedback=SimpleNamespace(block_reason=types.BlockedReason.SAFETY),
            usage_metadata=None,
            text=None,
        )

    _install_gemini_event_stream(provider, prompt_blocked())
    blocked = await provider.generate_stream_with_metadata("event prompt")
    assert blocked.generation_status == "blocked"
    assert blocked.finish_reason == "SAFETY"
