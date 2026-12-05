"""Comprehensive tests for bounded continuation across all 4 whole-document summary stages.

Covers BOTH execution paths:
- C2 asynchronous worker + SSE route (POST /api/v1/conversations/{id}/chat)
- Legacy synchronous summary route (POST /api/v1/conversations/{id}/chat/sync & DocumentSummaryService)

Stages covered:
1. Direct summary
2. Map stage (every map group)
3. Intermediate Reduce stage (every intermediate reduce group)
4. Final Reduce stage
"""
from __future__ import annotations

import asyncio
import json
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, settings
from app.llm import MockLLMProvider, reset_llm_provider, set_llm_provider
from app.llm.base import (
    GenerationOutcome,
    GenerationResult,
    GenerationTerminal,
    GenerationUsage,
    TextDelta,
)
from app.main import app
from app.models.chunk import DocumentChunk
from app.models.document import Document
from app.services import chat_generation_worker as worker_module
from app.services.chat_generation_context import (
    build_whole_document_summary_snapshot_fields,
    prepare_snapshot,
)
from app.services.chat_generation_worker import ChatGenerationWorker
from app.services.conversation_service import _IN_MEMORY_CONVERSATIONS, _IN_MEMORY_MESSAGES
from app.services.document_service import _IN_MEMORY_DOCUMENTS
from app.services.document_summary_service import DocumentSummaryError, DocumentSummaryService
from app.services.ingestion_service import _IN_MEMORY_CHUNKS
from app.services.workspace_service import _IN_MEMORY_WORKSPACES
from app.web_search import reset_web_search_provider, set_web_search_provider
from app.web_search.mock_provider import MockWebSearchProvider
from tests.c2_async_test_harness import install_c2_async_harness

client = TestClient(app)
USER_ID = uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
HEADERS = {"Authorization": f"Bearer test-token:{USER_ID}"}


@pytest.fixture(autouse=True)
def clean_state(monkeypatch):
    for store in (
        _IN_MEMORY_WORKSPACES,
        _IN_MEMORY_CONVERSATIONS,
        _IN_MEMORY_MESSAGES,
        _IN_MEMORY_DOCUMENTS,
        _IN_MEMORY_CHUNKS,
    ):
        store.clear()
    install_c2_async_harness(monkeypatch)
    set_llm_provider(MockLLMProvider())
    set_web_search_provider(MockWebSearchProvider())
    yield
    reset_llm_provider()
    reset_web_search_provider()
    for store in (
        _IN_MEMORY_WORKSPACES,
        _IN_MEMORY_CONVERSATIONS,
        _IN_MEMORY_MESSAGES,
        _IN_MEMORY_DOCUMENTS,
        _IN_MEMORY_CHUNKS,
    ):
        store.clear()


def _create_conversation(name: str = "Summary Cont Workspace") -> tuple[str, str]:
    ws_id = client.post("/api/v1/workspaces", headers=HEADERS, json={"name": name}).json()["id"]
    conv_id = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations",
        headers=HEADERS,
        json={"title": "Whole-doc continuation"},
    ).json()["id"]
    return ws_id, conv_id


def _add_document(
    workspace_id: str,
    name: str,
    contents: list[str],
    *,
    page_starts: list[int] | None = None,
    token_counts: list[int] | None = None,
) -> Document:
    ws_uuid = uuid.UUID(workspace_id)
    doc_id = uuid.uuid4()
    now = datetime.now(timezone.utc)
    doc = Document(
        id=doc_id,
        workspace_id=ws_uuid,
        user_id=USER_ID,
        original_filename=name,
        storage_path=f"{workspace_id}/{doc_id}/{name}",
        mime_type="application/pdf",
        file_size=4096,
        status="processed",
        embedding_status="completed",
        created_at=now,
    )
    _IN_MEMORY_DOCUMENTS[doc_id] = doc
    chunks = []
    for idx, text in enumerate(contents):
        page = page_starts[idx] if page_starts else idx + 1
        tok = token_counts[idx] if token_counts else max(1, len(text.split()))
        chunks.append(
            DocumentChunk(
                id=uuid.uuid4(),
                document_id=doc_id,
                workspace_id=ws_uuid,
                user_id=USER_ID,
                chunk_index=idx,
                content=text,
                page_number_start=page,
                page_number_end=page,
                token_count=tok,
                embedding=[0.01] * 1024,
                created_at=now,
            )
        )
    _IN_MEMORY_CHUNKS[doc_id] = chunks
    return doc


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.strip().split("\n\n"):
        event_name = "message"
        data_line = None
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_line = line.split(":", 1)[1].strip()
        if data_line:
            events.append((event_name, json.loads(data_line)))
    return events


class _StageAwareSummaryProvider(MockLLMProvider):
    """Provider supporting both C2 `generate_events` and legacy `generate_with_metadata`.

    Can inject MAX_TOKENS truncations, multi-attempt continuations, overlapping tails,
    provider errors, or timeouts on any targeted stage (`direct`, `map`, `reduce_intermediate`, `reduce_final`).
    """

    def __init__(self, handler):
        super().__init__()
        self._handler = handler
        self.calls: list[dict] = []

    @staticmethod
    def classify_stage(prompt: str) -> str:
        is_cont = "<PARTIAL_ASSISTANT_RESPONSE>" in prompt
        if "<DOCUMENT_EVIDENCE>" in prompt:
            base = "direct" if "Write the final concise summary." in prompt else "map"
        elif "Combine these notes" in prompt:
            base = "reduce_intermediate"
        else:
            base = "reduce_final"
        return f"{base}:cont" if is_cont else base

    @staticmethod
    def extract_sources(prompt: str) -> list[int]:
        # Ignore any partial assistant response section when identifying original prompt sources.
        head = prompt.split("<PARTIAL_ASSISTANT_RESPONSE>", 1)[0]
        return sorted({int(v) for v in re.findall(r"\[Source (\d+)\]", head)})

    def _next_outcome(self, prompt: str, system_instruction: str | None, kwargs: dict):
        stage = self.classify_stage(prompt)
        sources = self.extract_sources(prompt)
        call_info = {
            "index": len(self.calls),
            "stage": stage,
            "sources": sources,
            "prompt": prompt,
            "max_output_tokens": kwargs.get("max_output_tokens"),
        }
        self.calls.append(call_info)
        return self._handler(call_info)

    async def generate_with_metadata(self, prompt, system_instruction=None, **kwargs):
        result = self._next_outcome(prompt, system_instruction, kwargs)
        if isinstance(result, BaseException):
            raise result
        text, finish_reason, usage = result
        return GenerationResult(
            text=text,
            completed=finish_reason == "STOP",
            finish_reason=finish_reason,
            candidate_count=1,
            input_tokens=usage.input_tokens if usage else 100,
            output_tokens=usage.output_tokens if usage else 50,
            total_tokens=usage.total_tokens if usage else 150,
        )

    async def generate_events(self, prompt, system_instruction=None, **kwargs):
        result = self._next_outcome(prompt, system_instruction, kwargs)
        if isinstance(result, BaseException):
            raise result
        text, finish_reason, usage = result
        if isinstance(finish_reason, tuple):
            # Explicit failure terminal: ("FAILED", error_type, error_code)
            _, error_type, error_code = finish_reason
            if text:
                yield TextDelta(text=text)
            yield GenerationTerminal(
                status=GenerationOutcome.FAILED,
                error_type=error_type,
                error_code=error_code,
            )
            return
        if text:
            yield TextDelta(text=text)
        outcome_map = {
            "STOP": GenerationOutcome.COMPLETED,
            "MAX_TOKENS": GenerationOutcome.INCOMPLETE,
            "SAFETY": GenerationOutcome.BLOCKED,
        }
        yield GenerationTerminal(
            status=outcome_map.get(finish_reason, GenerationOutcome.UNVERIFIED),
            finish_reason=finish_reason,
            candidate_count=1,
            usage=usage or GenerationUsage(input_tokens=100, output_tokens=50, total_tokens=150),
        )


# ---------------------------------------------------------------------------
# 1. Output-budget configuration validation
# ---------------------------------------------------------------------------


def test_effective_output_budget_configuration_defaults_and_bounds():
    cfg = Settings(_env_file=None, ENVIRONMENT="test")
    assert cfg.CHAT_MAX_OUTPUT_TOKENS == 8192
    assert cfg.LLM_MAX_OUTPUT_TOKENS == 2048
    assert cfg.DOCUMENT_SUMMARY_MAP_OUTPUT_TOKENS == 1024
    assert cfg.LLM_MAX_CONTINUATION_ATTEMPTS == 3
    assert cfg.LLM_CONTINUATION_TAIL_CHARS == 6000
    # Worst-case continued intermediate map segment (4 * 1024 = 4096) stays well below
    # the 75% effective input budget (9000) so hierarchical reduction remains packable.
    effective_input_budget = int(cfg.DOCUMENT_SUMMARY_INPUT_TOKEN_BUDGET * 0.75)
    assert cfg.DOCUMENT_SUMMARY_MAP_OUTPUT_TOKENS * (1 + cfg.LLM_MAX_CONTINUATION_ATTEMPTS) < effective_input_budget

    with pytest.raises(ValueError):
        Settings(_env_file=None, ENVIRONMENT="test", LLM_MAX_OUTPUT_TOKENS=8193)
    with pytest.raises(ValueError):
        Settings(_env_file=None, ENVIRONMENT="test", DOCUMENT_SUMMARY_MAP_OUTPUT_TOKENS=2049)
    with pytest.raises(ValueError):
        Settings(_env_file=None, ENVIRONMENT="test", LLM_MAX_CONTINUATION_ATTEMPTS=6)


# ---------------------------------------------------------------------------
# 2. All 4 summary stages: C2 worker + SSE AND Legacy service / /chat/sync
# ---------------------------------------------------------------------------


def test_direct_summary_continuation_both_c2_worker_and_legacy_sync():
    """Direct summary hitting MAX_TOKENS completes with dedup and citations on both C2 and legacy /chat/sync."""
    ws_id, conv_id = _create_conversation()
    doc = _add_document(
        ws_id,
        "DirectStages.pdf",
        ["Photosynthesis captures sunlight in chloroplasts.", "Calvin cycle fixes carbon into glucose."],
        page_starts=[2, 6],
    )

    def make_handler():
        attempt = {"direct": 0}

        def handler(info):
            if info["stage"] == "direct":
                attempt["direct"] += 1
                return (
                    "Photosynthesis captures sunlight [Source 1], and the Calvin cycle fixes",
                    "MAX_TOKENS",
                    GenerationUsage(input_tokens=120, output_tokens=90, total_tokens=210),
                )
            assert info["stage"] == "direct:cont"
            assert "<PARTIAL_ASSISTANT_RESPONSE>" in info["prompt"]
            return (
                "the Calvin cycle fixes carbon into glucose [Source 2].",
                "STOP",
                GenerationUsage(input_tokens=180, output_tokens=40, total_tokens=220),
            )

        return handler

    # A. C2 Worker route
    c2_provider = _StageAwareSummaryProvider(make_handler())
    set_llm_provider(c2_provider)
    c2_res = client.post(
        f"/api/v1/conversations/{conv_id}/chat",
        headers=HEADERS,
        json={"content": "Summarize the entire document", "document_id": str(doc.id)},
    )
    assert c2_res.status_code == 200
    c2_events = _parse_sse(c2_res.text)
    completed = next(data for name, data in c2_events if name == "completed")
    assert not any(name == "incomplete" for name, _ in c2_events)
    assert completed["content"].count("the Calvin cycle fixes") == 1
    assert "[Doc: DirectStages.pdf, p. 2]" in completed["content"]
    assert "[Doc: DirectStages.pdf, p. 6]" in completed["content"]
    assert [c["page_start"] for c in completed["citations"]] == [2, 6]
    assert completed["generation_metadata"]["continuation_attempts"] == 1
    assert completed["generation_metadata"]["total_token_count"] == 430

    # B. Legacy /chat/sync route (RAGService -> DocumentSummaryService)
    legacy_provider = _StageAwareSummaryProvider(make_handler())
    set_llm_provider(legacy_provider)
    sync_res = client.post(
        f"/api/v1/conversations/{conv_id}/chat/sync",
        headers=HEADERS,
        json={"content": "Summarize the entire document", "document_id": str(doc.id)},
    )
    assert sync_res.status_code == 200
    sync_body = sync_res.json()
    assert sync_body["generation_status"] == "completed"
    assert sync_body["content"].count("the Calvin cycle fixes") == 1
    assert "[Doc: DirectStages.pdf, p. 2]" in sync_body["content"]
    assert "[Doc: DirectStages.pdf, p. 6]" in sync_body["content"]
    assert [c["page_start"] for c in sync_body["citations"]] == [2, 6]
    assert len(legacy_provider.calls) == 2


def test_map_stage_multi_attempt_continuation_preserves_order_sources_and_no_dup(monkeypatch):
    """Map group 2 hits MAX_TOKENS twice, continues to STOP before map group 3 starts, on both C2 and legacy."""
    monkeypatch.setattr(settings, "DOCUMENT_SUMMARY_INPUT_TOKEN_BUDGET", 4000)
    ws_id, conv_id = _create_conversation()
    doc = _add_document(
        ws_id,
        "MapStage.pdf",
        [f"Chapter {i} core concept. " + "detail " * 2200 for i in range(1, 4)],
        page_starts=[1, 4, 9],
    )

    def make_handler():
        map2_cont = {"n": 0}

        def handler(info):
            stage = info["stage"]
            sources = info["sources"]
            if stage == "map":
                if sources == [2]:
                    return (
                        "Map2 part A covers chapter two [Source 2] and introduces the core",
                        "MAX_TOKENS",
                        None,
                    )
                markers = " ".join(f"[Source {s}]" for s in sources)
                return f"Map notes for {markers}.", "STOP", None
            if stage == "map:cont":
                assert sources == [2]
                map2_cont["n"] += 1
                if map2_cont["n"] == 1:
                    return (
                        "introduces the core mechanism before explaining phase two",
                        "MAX_TOKENS",
                        None,
                    )
                return (
                    "explaining phase two completely [Source 2].",
                    "STOP",
                    None,
                )
            assert stage == "reduce_final"
            # Verify map_2 finished completely before reduce_final and has zero duplicate phrases.
            assert "Map2 part A covers chapter two [Source 2] and introduces the core mechanism before explaining phase two completely [Source 2]." in info["prompt"]
            assert info["prompt"].count("introduces the core") == 1
            assert info["prompt"].count("explaining phase two") == 1
            assert all(f"[Source {i}]" in info["prompt"] for i in (1, 2, 3))
            return "Complete synthesis [Source 1] [Source 2] [Source 3].", "STOP", None

        return handler

    # A. C2 Worker route
    c2_provider = _StageAwareSummaryProvider(make_handler())
    set_llm_provider(c2_provider)
    c2_res = client.post(
        f"/api/v1/conversations/{conv_id}/chat",
        headers=HEADERS,
        json={"content": "Summarize the entire document", "document_id": str(doc.id)},
    )
    assert c2_res.status_code == 200
    events = _parse_sse(c2_res.text)
    completed = next(data for name, data in events if name == "completed")
    assert [c["stage"] for c in c2_provider.calls] == [
        "map",
        "map",
        "map:cont",
        "map:cont",
        "map",
        "reduce_final",
    ]
    assert [c["page_start"] for c in completed["citations"]] == [1, 4, 9]
    assert completed["generation_metadata"]["continuation_attempts"] == 2
    assert completed["generation_metadata"]["calls"] == 6

    # B. Legacy DocumentSummaryService route
    legacy_provider = _StageAwareSummaryProvider(make_handler())
    legacy_result = asyncio.run(
        DocumentSummaryService.summarize_document(
            None, doc, uuid.UUID(ws_id), USER_ID, "Summarize the entire document", legacy_provider
        )
    )
    assert [c["stage"] for c in legacy_provider.calls] == [
        "map",
        "map",
        "map:cont",
        "map:cont",
        "map",
        "reduce_final",
    ]
    assert "[Source 1]" in legacy_result.raw_content
    assert "[Source 2]" in legacy_result.raw_content
    assert "[Source 3]" in legacy_result.raw_content


def test_intermediate_reduce_and_final_reduce_continuation_preserve_all_12_sources(monkeypatch):
    """12-chunk recursive reduction continues cleanly during BOTH reduce_intermediate AND reduce_final on C2 and legacy."""
    monkeypatch.setattr(settings, "DOCUMENT_SUMMARY_INPUT_TOKEN_BUDGET", 4000)
    monkeypatch.setattr(settings, "DOCUMENT_SUMMARY_MAP_OUTPUT_TOKENS", 1024)
    ws_id, conv_id = _create_conversation()
    doc = _add_document(
        ws_id,
        "Hierarchical12.pdf",
        [f"Section {i} indexed fact. " + "fact " * 2200 for i in range(1, 13)],
        page_starts=[1] * 4 + [2] * 4 + [3] * 4,
    )

    def make_handler():
        state = {"inter_calls": 0, "inter_cont_done": False, "final_cont_done": False}

        def handler(info):
            stage = info["stage"]
            sources = info["sources"]
            markers = " ".join(f"[Source {s}]" for s in sources)
            if stage == "map":
                # Make map notes ~260 words so 12 notes (~3200 tokens) force intermediate reduction (>3000 budget).
                return f"Map claim {markers} " + "mapfact " * 230, "STOP", None
            if stage == "reduce_intermediate":
                state["inter_calls"] += 1
                if state["inter_calls"] == 1:
                    # Truncate the first intermediate reduction group mid-thought!
                    half = sources[: max(1, len(sources) // 2)]
                    first_markers = " ".join(f"[Source {s}]" for s in half)
                    return (
                        f"Intermediate group one begins with {first_markers} and continues with key",
                        "MAX_TOKENS",
                        None,
                    )
                return f"Compact reduced notes {markers} " + "condensed " * 30, "STOP", None
            if stage == "reduce_intermediate:cont":
                state["inter_cont_done"] = True
                rest = sources[max(1, len(sources) // 2) :]
                rest_markers = " ".join(f"[Source {s}]" for s in rest)
                return (
                    f"continues with key findings for {rest_markers}.",
                    "STOP",
                    None,
                )
            if stage == "reduce_final":
                # All 12 original source markers MUST have survived map + continued intermediate reduce!
                assert all(f"[Source {i}]" in info["prompt"] for i in range(1, 13))
                assert info["prompt"].count("continues with key") == 1
                return (
                    "Final whole-document summary covers early sections [Source 1] [Source 2] [Source 3] "
                    "[Source 4] [Source 5] [Source 6] and transitions to",
                    "MAX_TOKENS",
                    None,
                )
            assert stage == "reduce_final:cont"
            state["final_cont_done"] = True
            return (
                "transitions to later sections [Source 7] [Source 8] [Source 9] [Source 10] [Source 11] [Source 12].",
                "STOP",
                None,
            )

        return handler, state

    # A. C2 Worker route
    c2_handler, c2_state = make_handler()
    c2_provider = _StageAwareSummaryProvider(c2_handler)
    set_llm_provider(c2_provider)
    c2_res = client.post(
        f"/api/v1/conversations/{conv_id}/chat",
        headers=HEADERS,
        json={"content": "Summarize the entire document", "document_id": str(doc.id)},
    )
    assert c2_res.status_code == 200
    events = _parse_sse(c2_res.text)
    completed = next(data for name, data in events if name == "completed")
    assert c2_state["inter_cont_done"] is True
    assert c2_state["final_cont_done"] is True
    assert completed["content"].count("transitions to") == 1
    expected_chunks = {str(ch.id) for ch in _IN_MEMORY_CHUNKS[doc.id]}
    assert {c["chunk_id"] for c in completed["citations"]} == expected_chunks
    assert completed["generation_metadata"]["continuation_attempts"] == 2
    assert completed["summary"]["generation_complete"] is True
    assert completed["summary"]["summary_returned"] is True

    # B. Legacy /chat/sync route
    legacy_handler, legacy_state = make_handler()
    legacy_provider = _StageAwareSummaryProvider(legacy_handler)
    set_llm_provider(legacy_provider)
    sync_res = client.post(
        f"/api/v1/conversations/{conv_id}/chat/sync",
        headers=HEADERS,
        json={"content": "Summarize the entire document", "document_id": str(doc.id)},
    )
    assert sync_res.status_code == 200
    sync_body = sync_res.json()
    assert legacy_state["inter_cont_done"] is True
    assert legacy_state["final_cont_done"] is True
    assert sync_body["generation_status"] == "completed"
    assert sync_body["content"].count("transitions to") == 1
    assert {c["chunk_id"] for c in sync_body["citations"]} == expected_chunks


# ---------------------------------------------------------------------------
# 3. Exhausted continuation budget & provider errors across summary stages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exhausted_stage", ["map", "reduce_intermediate", "reduce_final"])
def test_summary_stage_continuation_exhausted_fails_safely_and_identifies_stage(
    monkeypatch, caplog, exhausted_stage,
):
    """When any summary stage exhausts continuation attempts, neither C2 nor legacy completes and exact stage is reported."""
    monkeypatch.setattr(settings, "DOCUMENT_SUMMARY_INPUT_TOKEN_BUDGET", 4000)
    monkeypatch.setattr(settings, "DOCUMENT_SUMMARY_MAP_OUTPUT_TOKENS", 1024)
    monkeypatch.setattr(settings, "LLM_MAX_CONTINUATION_ATTEMPTS", 2)
    ws_id, conv_id = _create_conversation()
    chunk_count = 12 if exhausted_stage == "reduce_intermediate" else 3
    doc = _add_document(
        ws_id,
        f"Exhausted-{exhausted_stage}.pdf",
        [f"Indexed fact {i}. " + "fact " * 2200 for i in range(1, chunk_count + 1)],
    )

    def make_handler():
        seq = {"n": 0}

        def handler(info):
            stage = info["stage"]
            sources = info["sources"]
            markers = " ".join(f"[Source {s}]" for s in sources)
            base = stage.split(":", 1)[0]
            if base == exhausted_stage and (exhausted_stage != "map" or sources == [2]):
                seq["n"] += 1
                # Distinct non-overlapping text each attempt so retry limit (2) is genuinely exhausted.
                return f"Truncated {exhausted_stage} chunk-{seq['n']} {markers}. ", "MAX_TOKENS", None
            if stage == "map":
                return f"Map claim {markers} " + "mapfact " * 230, "STOP", None
            return f"Reduced notes {markers} " + "condensed " * 25, "STOP", None

        return handler

    # A. C2 Worker route
    c2_provider = _StageAwareSummaryProvider(make_handler())
    set_llm_provider(c2_provider)
    with caplog.at_level("WARNING", logger="app.services.document_summary_service"):
        c2_res = client.post(
            f"/api/v1/conversations/{conv_id}/chat",
            headers=HEADERS,
            json={"content": "Summarize the entire document", "document_id": str(doc.id)},
        )
    assert c2_res.status_code == 200
    events = _parse_sse(c2_res.text)
    assert not any(name == "completed" for name, _ in events)
    incomplete = next(data for name, data in events if name == "incomplete")
    meta = incomplete["generation_metadata"]
    assert meta["continuation_attempts"] == 2
    assert meta["continuation_exhausted"] is True
    assert meta["continuation_stop_reason"] == "max_attempts"
    expected_failed_stage = "map_2" if exhausted_stage == "map" else exhausted_stage
    assert meta["failed_stage"] == expected_failed_stage
    assert f'"stage": "{exhausted_stage}"' in caplog.text
    assert incomplete["summary"]["generation_complete"] is False
    assert incomplete["summary"]["summary_returned"] is False

    if exhausted_stage in {"map", "reduce_intermediate"}:
        # Intermediate truncated notes must NEVER leak into the final assistant response!
        assert f"Truncated {exhausted_stage}" not in incomplete["content"]
        assert incomplete["citations"] == []
        # Map group 2 exhaustion must NEVER proceed to map group 3!
        if exhausted_stage == "map":
            assert [c["sources"] for c in c2_provider.calls] == [[1], [2], [2], [2]]
    else:
        assert "Truncated reduce_final chunk-1" in incomplete["content"]
        assert "Truncated reduce_final chunk-3" in incomplete["content"]

    # B. Legacy DocumentSummaryService route raises DocumentSummaryError identifying the exact stage
    legacy_provider = _StageAwareSummaryProvider(make_handler())
    with pytest.raises(DocumentSummaryError, match=rf"stage '{exhausted_stage}'"):
        asyncio.run(
            DocumentSummaryService.summarize_document(
                None, doc, uuid.UUID(ws_id), USER_ID, "Summarize the entire document", legacy_provider
            )
        )
    if exhausted_stage == "map":
        assert [c["sources"] for c in legacy_provider.calls] == [[1], [2], [2], [2]]


def test_map_and_intermediate_reduce_timeout_or_error_during_continuation_never_leaks_notes(monkeypatch):
    """Timeout or provider failure during intermediate summary continuation fails safely without leaking intermediate text."""
    monkeypatch.setattr(settings, "DOCUMENT_SUMMARY_INPUT_TOKEN_BUDGET", 4000)
    ws_id, conv_id = _create_conversation()
    doc = _add_document(
        ws_id,
        "MapTimeout.pdf",
        [f"Fact {i}. " + "fact " * 2200 for i in range(1, 4)],
    )

    # 1. Timeout during map_1 continuation -> interrupted / provider_timeout, no map_2 call, no leaked notes
    def timeout_handler(info):
        if info["stage"] == "map":
            return "SECRET_MAP_INTERMEDIATE_NOTE [Source 1]", "MAX_TOKENS", None
        return "", ("FAILED", "LLMTimeoutError", None), None

    timeout_provider = _StageAwareSummaryProvider(timeout_handler)
    set_llm_provider(timeout_provider)
    res_timeout = client.post(
        f"/api/v1/conversations/{conv_id}/chat",
        headers=HEADERS,
        json={"content": "Summarize the entire document", "document_id": str(doc.id)},
    )
    events_timeout = _parse_sse(res_timeout.text)
    assert not any(name == "completed" for name, _ in events_timeout)
    interrupted = next(data for name, data in events_timeout if name == "interrupted")
    assert "SECRET_MAP_INTERMEDIATE_NOTE" not in interrupted["content"]
    assert interrupted["citations"] == []
    assert interrupted["generation_metadata"]["failed_stage"] == "map_1"
    assert interrupted["generation_metadata"]["error_type"] == "LLMTimeoutError"
    assert len(timeout_provider.calls) == 2  # map_1 + failed continuation; never proceeded to map_2

    # 2. Provider error during map_1 continuation on legacy route -> DocumentSummaryError naming 'map'
    def err_handler(info):
        if info["stage"] == "map":
            return "SECRET_MAP_INTERMEDIATE_NOTE [Source 1]", "MAX_TOKENS", None
        return RuntimeError("upstream 503")

    legacy_err_provider = _StageAwareSummaryProvider(err_handler)
    with pytest.raises(DocumentSummaryError, match=r"stage 'map'"):
        asyncio.run(
            DocumentSummaryService.summarize_document(
                None, doc, uuid.UUID(ws_id), USER_ID, "Summarize the entire document", legacy_err_provider
            )
        )


# ---------------------------------------------------------------------------
# 4. Stop Generation / cancellation between summary stages
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stop_generation_between_map_stages_halts_immediately(monkeypatch):
    """User cancellation triggered right after map_1 finishes halts immediately before map_2 runs."""
    monkeypatch.setattr(settings, "DOCUMENT_SUMMARY_INPUT_TOKEN_BUDGET", 4000)
    ws_id, _ = _create_conversation()
    doc = _add_document(
        ws_id,
        "CancelBetweenStages.pdf",
        [f"Fact {i}. " + "fact " * 2200 for i in range(1, 4)],
    )
    chunks = _IN_MEMORY_CHUNKS[doc.id]
    summary_fields = build_whole_document_summary_snapshot_fields(
        chunks, doc, "Summarize the entire document", MockLLMProvider()
    )
    raw_snapshot = {
        "original_request": "Summarize the entire document",
        "normalized_mode": "Detailed Guidance",
        "workspace_id": ws_id,
        "selected_document_ids": [str(doc.id)],
        "history": [],
        "resolved_document_references": {"document_id": str(doc.id), "resolution": "explicit"},
        "generation_path": "whole_document_summary",
        "system_instruction": summary_fields["system_instruction"],
        "prompt_plan": summary_fields["prompt_plan"],
        "evidence": summary_fields["evidence"],
        "routing_decisions": {"route": "WHOLE_DOCUMENT_SUMMARY", "evidence_sufficient": True},
        "citation_sources": summary_fields["citation_sources"],
        "web_results": [],
        "solver_output": None,
        "whole_document_source_chunks": summary_fields["whole_document_source_chunks"],
        "whole_document_summary_plan": summary_fields["whole_document_summary_plan"],
    }
    prepared = prepare_snapshot(raw_snapshot, provider=MockLLMProvider())

    gen_id = uuid.uuid4()
    dispatch_token = uuid.uuid4()
    worker_token = uuid.uuid4()
    msg_id = uuid.uuid4()

    class _CancelAfterMap1DB:
        def __init__(self):
            self.checkpoints = []
            self.finalized = None

        async def execute(self, statement, params):
            sql = str(statement)

            class _Res:
                def __init__(self, row=None, scalar=None):
                    self._row = row
                    self._scalar = scalar

                def mappings(self):
                    return self

                def first(self):
                    return self._row

                def scalar(self):
                    return self._scalar

            if "claim_chat_generation_worker" in sql:
                return _Res({"worker_token": worker_token, "worker_epoch": 1, "state": "running"})
            if "read_chat_generation_context_snapshot" in sql:
                return _Res({
                    "snapshot_version": prepared.version,
                    "snapshot_payload": prepared.payload,
                    "context_hash": prepared.context_hash,
                })
            if "checkpoint_chat_generation" in sql:
                self.checkpoints.append(dict(params))
                return _Res(scalar=True)
            if "heartbeat_chat_generation_worker_status" in sql:
                # Cancel becomes active as soon as map_1 has written its checkpoint.
                if len(self.checkpoints) >= 1:
                    return _Res({"state": "cancel_requested", "cancellation_reason": "user_requested"})
                return _Res({"state": "running", "cancellation_reason": None})
            if "finalize_chat_generation_worker" in sql:
                self.finalized = dict(params)
                return _Res(scalar=msg_id)
            raise AssertionError(f"Unexpected SQL: {sql}")

        async def commit(self):
            pass

    db = _CancelAfterMap1DB()

    @asynccontextmanager
    async def session_factory():
        yield db

    provider = _StageAwareSummaryProvider(lambda info: ("Map 1 completed [Source 1].", "STOP", None))
    worker = ChatGenerationWorker(
        session_factory=session_factory,
        provider_factory=lambda _cfg: provider,
        heartbeat_seconds=60,  # Long heartbeat proves inter-stage active cancellation check works!
        token_counter=lambda text: max(1, len(text.split())),
    )

    result = await worker.run(gen_id, dispatch_token)

    assert result == str(msg_id)
    assert len(provider.calls) == 1  # map_1 ran; map_2, map_3, reduce_final NEVER ran!
    assert db.finalized["terminal_state"] == "interrupted"
    assert db.finalized["termination_reason"] == "user_cancelled"
    assert db.finalized["content"] == ""
    meta = json.loads(db.finalized["metadata"])
    assert meta["summary"]["generation_complete"] is False
    assert meta["summary"]["summary_returned"] is False
