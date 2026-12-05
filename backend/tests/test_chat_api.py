"""Integration tests for Phase 8 Grounded RAG Chat API and Streaming."""
import uuid
import json
from datetime import datetime, timezone
import pytest
from fastapi.testclient import TestClient
from app.core.config import settings

from app.main import app
from app.models.chunk import DocumentChunk
from app.models.document import Document
from app.services.ingestion_service import _IN_MEMORY_CHUNKS
from app.services.document_service import _IN_MEMORY_DOCUMENTS
from app.services.workspace_service import _IN_MEMORY_WORKSPACES
from app.services.conversation_service import _IN_MEMORY_CONVERSATIONS, _IN_MEMORY_MESSAGES
from app.services.conversation_service import ConversationService
from app.schemas.message import MessageCreate
from app.ml.loader import set_embedding_provider, set_reranker_provider
from app.ml.mock_provider import MockEmbeddingProvider
from app.ml.reranker_mock import MockRerankerProvider
from app.llm import set_llm_provider, reset_llm_provider, MockLLMProvider, LLMProviderError
from app.llm.base import (
    BaseLLMProvider,
    GenerationOutcome,
    GenerationResult,
    GenerationTerminal,
    GenerationUsage,
    TextDelta,
)
from tests.c2_async_test_harness import install_c2_async_harness

client = TestClient(app)

USER_A_ID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
USER_B_ID = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"

HEADERS_A = {"Authorization": f"Bearer test-token:{USER_A_ID}"}
HEADERS_B = {"Authorization": f"Bearer test-token:{USER_B_ID}"}


def _parse_sse_events(body: str) -> list[tuple[str, dict]]:
    parsed: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        name = next((line[7:].strip() for line in block.splitlines() if line.startswith("event: ")), None)
        data = next((line[6:].strip() for line in block.splitlines() if line.startswith("data: ")), None)
        if name and data:
            parsed.append((name, json.loads(data)))
    return parsed


@pytest.fixture(autouse=True)
def setup_test_environment(monkeypatch):
    """Ensure clean test doubles, C2 async harness, and in-memory stores for every chat test."""
    install_c2_async_harness(monkeypatch)
    set_embedding_provider(MockEmbeddingProvider())
    set_reranker_provider(MockRerankerProvider())
    set_llm_provider(MockLLMProvider(
        default_response="Photosynthesis creates glucose and oxygen [Source 1].",
        tokens=["Photosynthesis ", "creates ", "glucose ", "and ", "oxygen ", "[Source 1]."],
    ))
    _IN_MEMORY_CHUNKS.clear()
    _IN_MEMORY_DOCUMENTS.clear()
    _IN_MEMORY_WORKSPACES.clear()
    _IN_MEMORY_CONVERSATIONS.clear()
    _IN_MEMORY_MESSAGES.clear()
    yield
    set_embedding_provider(None)
    set_reranker_provider(None)
    reset_llm_provider()
    _IN_MEMORY_CHUNKS.clear()
    _IN_MEMORY_DOCUMENTS.clear()
    _IN_MEMORY_WORKSPACES.clear()
    _IN_MEMORY_CONVERSATIONS.clear()
    _IN_MEMORY_MESSAGES.clear()


def create_user_workspace_and_conversation(user_headers=HEADERS_A):
    """Helper to setup a workspace and conversation thread."""
    ws_res = client.post("/api/v1/workspaces", headers=user_headers, json={"name": "Biology 101"})
    assert ws_res.status_code == 201
    ws_id = ws_res.json()["id"]

    conv_res = client.post(
        f"/api/v1/workspaces/{ws_id}/conversations",
        headers=user_headers,
        json={"title": "Photosynthesis Study"},
    )
    assert conv_res.status_code == 201
    conv_id = conv_res.json()["id"]
    return ws_id, conv_id


@pytest.mark.asyncio
async def test_conversation_service_persists_assistant_with_explicit_status():
    _, conv_id = create_user_workspace_and_conversation()

    message = await ConversationService.create_message(
        db=None,
        conversation_id=uuid.UUID(conv_id),
        user_id=uuid.UUID(USER_A_ID),
        data=MessageCreate(role="assistant", content="A partial but useful answer"),
        generation_status="incomplete",
    )

    assert message is not None
    assert message.role == "assistant"
    assert message.generation_status == "incomplete"

    with pytest.raises(ValueError, match="supported generation_status"):
        await ConversationService.create_message(
            db=None,
            conversation_id=uuid.UUID(conv_id),
            user_id=uuid.UUID(USER_A_ID),
            data=MessageCreate(role="assistant", content="Unknown outcome"),
            generation_status="unknown",
        )


def test_unauthenticated_chat_rejected():
    fake_conv = str(uuid.uuid4())
    res = client.post(f"/api/v1/conversations/{fake_conv}/chat", json={"content": "Hello"})
    assert res.status_code == 401


def test_chat_conversation_not_found_or_forbidden():
    ws_id, conv_id = create_user_workspace_and_conversation(HEADERS_A)

    # User B attempts to access User A's conversation
    res = client.post(
        f"/api/v1/conversations/{conv_id}/chat",
        headers=HEADERS_B,
        json={"content": "What is photosynthesis?"},
    )
    assert res.status_code == 404


def test_chat_invalid_chat_mode():
    ws_id, conv_id = create_user_workspace_and_conversation(HEADERS_A)

    res = client.post(
        f"/api/v1/conversations/{conv_id}/chat/sync",
        headers=HEADERS_A,
        json={"content": "Question", "chat_mode": "Invalid Mode Name"},
    )
    assert res.status_code == 422
    assert "Invalid chat mode" in res.text


def test_chat_mismatched_workspace():
    ws_id, conv_id = create_user_workspace_and_conversation(HEADERS_A)
    random_ws = str(uuid.uuid4())

    res = client.post(
        f"/api/v1/conversations/{conv_id}/chat/sync",
        headers=HEADERS_A,
        json={"content": "Question", "workspace_id": random_ws},
    )
    assert res.status_code == 400
    assert "workspace does not match" in res.text


def test_chat_insufficient_evidence_deterministic_fallback(monkeypatch):
    """Verify when workspace has no documents, Gemini is NOT called and fallback is returned."""
    monkeypatch.setattr(settings, "WEB_SEARCH_FALLBACK_ENABLED", False)
    mock_llm = MockLLMProvider()
    set_llm_provider(mock_llm)

    ws_id, conv_id = create_user_workspace_and_conversation(HEADERS_A)

    # Ask question in empty workspace
    res = client.post(
        f"/api/v1/conversations/{conv_id}/chat/sync",
        headers=HEADERS_A,
        json={"content": "Explain the Calvin cycle in detail."},
    )
    assert res.status_code == 200
    data = res.json()

    # Evidence flag is False
    assert data["has_sufficient_evidence"] is False
    assert "couldn't find enough information" in data["content"]
    assert data["citations"] == []

    # LLM was NOT called!
    assert mock_llm.call_count == 0

    # Assistant fallback message was persisted
    msg_res = client.get(f"/api/v1/conversations/{conv_id}/messages", headers=HEADERS_A)
    assert msg_res.status_code == 200
    messages = msg_res.json()
    assert len(messages) == 2  # user question + assistant fallback
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert "couldn't find enough information" in messages[1]["content"]


@pytest.mark.parametrize("chat_mode", ["Light Guidance", "Detailed Guidance", "Full Solution"])
def test_chat_sync_grounded_answer_and_citations(chat_mode):
    """All user-facing chat modes retain grounded citations and use the chat budget."""
    ws_id, conv_id = create_user_workspace_and_conversation(HEADERS_A)
    ws_uuid = uuid.UUID(ws_id)
    u_uuid = uuid.UUID(USER_A_ID)

    # 1. Register a document and chunk in memory
    doc_id = uuid.uuid4()
    doc = Document(
        id=doc_id,
        workspace_id=ws_uuid,
        user_id=u_uuid,
        original_filename="Botany_Chapter_3.pdf",
        storage_path=f"{ws_id}/{doc_id}/Botany_Chapter_3.pdf",
        mime_type="application/pdf",
        file_size=1024,
        status="processed",
        embedding_status="completed",
        created_at=datetime.now(timezone.utc),
    )
    _IN_MEMORY_DOCUMENTS[doc_id] = doc

    content_text = "Photosynthesis occurs in chloroplasts. Chlorophyll captures sunlight to produce glucose."
    emb_provider = MockEmbeddingProvider()
    vec = emb_provider.encode_batch([content_text])[0]

    chunk_id = uuid.uuid4()
    chunk = DocumentChunk(
        id=chunk_id,
        document_id=doc_id,
        workspace_id=ws_uuid,
        user_id=u_uuid,
        chunk_index=0,
        content=content_text,
        page_number_start=7,
        page_number_end=8,
        token_count=20,
        embedding=vec,
        created_at=datetime.now(timezone.utc),
    )
    _IN_MEMORY_CHUNKS[doc_id] = [chunk]

    mock_llm = MockLLMProvider(
        default_response="Photosynthesis occurs in chloroplasts and generates glucose [Source 1].",
    )
    set_llm_provider(mock_llm)

    res = client.post(
        f"/api/v1/conversations/{conv_id}/chat/sync",
        headers=HEADERS_A,
        json={
            "content": "Photosynthesis occurs in chloroplasts sunlight glucose",
            "chat_mode": chat_mode,
        },
    )
    assert res.status_code == 200
    data = res.json()

    assert data["has_sufficient_evidence"] is True
    # Verify [Source 1] was converted to [Doc: Botany_Chapter_3.pdf, pp. 7-8]
    assert "[Doc: Botany_Chapter_3.pdf, pp. 7-8]" in data["content"]
    assert len(data["citations"]) == 1
    citation = data["citations"][0]
    assert citation["document_name"] == "Botany_Chapter_3.pdf"
    assert citation["chunk_id"] == str(chunk_id)
    assert citation["page_start"] == 7
    assert citation["page_end"] == 8

    # Verify the selected chat mode and its output budget reached the provider.
    assert mock_llm.call_count == 1
    assert chat_mode.upper() in mock_llm.last_system_instruction
    assert mock_llm.last_stream_kwargs["max_output_tokens"] == settings.CHAT_MAX_OUTPUT_TOKENS

    # Verify messages persisted in DB
    msg_res = client.get(f"/api/v1/conversations/{conv_id}/messages", headers=HEADERS_A)
    messages = msg_res.json()
    assert len(messages) == 2
    assert messages[1]["role"] == "assistant"
    assert len(messages[1]["citations"]) == 1


def test_chat_streaming_sse():
    """Verify SSE streaming yields status, token, and done events properly."""
    ws_id, conv_id = create_user_workspace_and_conversation(HEADERS_A)
    ws_uuid = uuid.UUID(ws_id)
    u_uuid = uuid.UUID(USER_A_ID)

    doc_id = uuid.uuid4()
    doc = Document(
        id=doc_id,
        workspace_id=ws_uuid,
        user_id=u_uuid,
        original_filename="Genetics.pdf",
        storage_path=f"{ws_id}/{doc_id}/Genetics.pdf",
        mime_type="application/pdf",
        file_size=2048,
        status="processed",
        embedding_status="completed",
        created_at=datetime.now(timezone.utc),
    )
    _IN_MEMORY_DOCUMENTS[doc_id] = doc

    dna_content = "DNA is a double helix composed of adenine, thymine, cytosine, and guanine."
    emb_provider = MockEmbeddingProvider()
    vec = emb_provider.encode_batch([dna_content])[0]

    chunk_id = uuid.uuid4()
    chunk = DocumentChunk(
        id=chunk_id,
        document_id=doc_id,
        workspace_id=ws_uuid,
        user_id=u_uuid,
        chunk_index=0,
        content=dna_content,
        page_number_start=1,
        page_number_end=1,
        token_count=18,
        embedding=vec,
        created_at=datetime.now(timezone.utc),
    )
    _IN_MEMORY_CHUNKS[doc_id] = [chunk]

    mock_llm = MockLLMProvider(
        tokens=["DNA ", "is ", "a ", "double ", "helix ", "[Source 1]."],
    )
    set_llm_provider(mock_llm)

    res = client.post(
        f"/api/v1/conversations/{conv_id}/chat",
        headers=HEADERS_A,
        json={"content": "DNA double helix adenine thymine", "chat_mode": "Full Solution"},
    )
    assert res.status_code == 200
    assert "text/event-stream" in res.headers["content-type"]

    events = _parse_sse_events(res.text)
    event_names = [name for name, _ in events]
    assert event_names[0] == "accepted"
    assert event_names[-1] == "completed"
    terminal = events[-1][1]

    assert terminal["generation_status"] == "completed"
    assert "[Doc: Genetics.pdf, p. 1]" in terminal["content"]
    assert len(terminal["citations"]) == 1
    assert terminal["citations"][0]["document_name"] == "Genetics.pdf"


@pytest.mark.parametrize(("generation_status", "finish_reason", "expected_event"), [
    ("completed", "STOP", "completed"),
    ("incomplete", "MAX_TOKENS", "incomplete"),
    ("blocked", "SAFETY", "failed"),
    ("blocked", "RECITATION", "failed"),
    ("interrupted", None, "interrupted"),
    ("unverified", None, "failed"),
    ("failed", None, "failed"),
])
def test_chat_generation_outcome_is_validated_persisted_once_and_returned(
    generation_status, finish_reason, expected_event,
):
    ws_id, conv_id = create_user_workspace_and_conversation(HEADERS_A)
    ws_uuid, user_uuid = uuid.UUID(ws_id), uuid.UUID(USER_A_ID)
    doc_id = uuid.uuid4()
    _IN_MEMORY_DOCUMENTS[doc_id] = Document(
        id=doc_id, workspace_id=ws_uuid, user_id=user_uuid,
        original_filename="Integrity.pdf", storage_path=f"{ws_id}/{doc_id}/Integrity.pdf",
        mime_type="application/pdf", file_size=100, status="processed",
        embedding_status="completed", created_at=datetime.now(timezone.utc),
    )
    evidence = "A documented fact used to validate the generated citation."
    chunk_id = uuid.uuid4()
    _IN_MEMORY_CHUNKS[doc_id] = [DocumentChunk(
        id=chunk_id, document_id=doc_id, workspace_id=ws_uuid, user_id=user_uuid,
        chunk_index=0, content=evidence, page_number_start=4, page_number_end=4,
        token_count=10, embedding=MockEmbeddingProvider().encode_batch([evidence])[0],
        created_at=datetime.now(timezone.utc),
    )]

    class OutcomeProvider(MockLLMProvider):
        async def generate_events(self, prompt, system_instruction=None, **kwargs):
            self.last_stream_kwargs = dict(kwargs)
            self.call_count += 1
            yield TextDelta("Partial documented explanation [Source 1].")
            usage = GenerationUsage(input_tokens=15, output_tokens=7, total_tokens=22)
            if generation_status == "interrupted":
                yield GenerationTerminal(
                    status=GenerationOutcome.FAILED,
                    usage=usage,
                    error_type="LLMTimeoutError",
                )
            else:
                outcome_map = {
                    "completed": GenerationOutcome.COMPLETED,
                    "incomplete": GenerationOutcome.INCOMPLETE,
                    "blocked": GenerationOutcome.BLOCKED,
                    "unverified": GenerationOutcome.UNVERIFIED,
                    "failed": GenerationOutcome.FAILED,
                }
                yield GenerationTerminal(
                    status=outcome_map[generation_status],
                    finish_reason=finish_reason,
                    candidate_count=1,
                    usage=usage,
                    error_type="LLMProviderError" if generation_status == "failed" else None,
                )

    set_llm_provider(OutcomeProvider())
    response = client.post(
        f"/api/v1/conversations/{conv_id}/chat", headers=HEADERS_A,
        json={"content": "Explain the documented fact"},
    )
    assert response.status_code == 200
    events = _parse_sse_events(response.text)
    terminal_events = [
        (name, data) for name, data in events
        if name in {"completed", "incomplete", "interrupted", "failed"}
    ]
    assert len(terminal_events) == 1
    terminal_name, terminal = terminal_events[0]
    assert terminal_name == expected_event
    assert terminal["generation_status"] == generation_status
    history = client.get(f"/api/v1/conversations/{conv_id}/messages", headers=HEADERS_A).json()
    assert len(history) == 2
    assert history[0]["role"] == "user" and history[0]["generation_status"] is None
    assistant = history[1]
    assert assistant["generation_status"] == generation_status
    if finish_reason:
        assert assistant["generation_metadata"]["finish_reason"] == finish_reason
    assert assistant["generation_metadata"]["prompt_token_count"] == 15
    if generation_status in {"completed", "incomplete", "interrupted"}:
        assert assistant["citations"][0]["chunk_id"] == str(chunk_id)
        assert "[Doc: Integrity.pdf, p. 4]" in assistant["content"]
    else:
        assert "Partial documented explanation" not in assistant["content"]
        assert assistant["citations"] == []


def test_legacy_stream_exhaustion_is_unverified_and_persisted_not_completed():
    # Frontend parser regression is exercised in deployment.test.mjs. The API's
    # terminal-state contract is covered here by ensuring status isn't inferred
    # from ordinary stream exhaustion by a legacy provider.
    ws_id, conv_id = create_user_workspace_and_conversation(HEADERS_A)
    ws_uuid, user_uuid = uuid.UUID(ws_id), uuid.UUID(USER_A_ID)
    doc_id = uuid.uuid4()
    _IN_MEMORY_DOCUMENTS[doc_id] = Document(
        id=doc_id, workspace_id=ws_uuid, user_id=user_uuid,
        original_filename="Legacy.pdf", storage_path=f"{ws_id}/{doc_id}/Legacy.pdf",
        mime_type="application/pdf", file_size=100, status="processed",
        embedding_status="completed", created_at=datetime.now(timezone.utc),
    )
    content = "A legacy stream fact for retrieval testing."
    _IN_MEMORY_CHUNKS[doc_id] = [DocumentChunk(
        id=uuid.uuid4(), document_id=doc_id, workspace_id=ws_uuid, user_id=user_uuid,
        chunk_index=0, content=content, page_number_start=1, page_number_end=1,
        token_count=8, embedding=MockEmbeddingProvider().encode_batch([content])[0],
        created_at=datetime.now(timezone.utc),
    )]

    class LegacyStreamProvider(MockLLMProvider):
        async def generate_stream(self, prompt, system_instruction=None, **kwargs):
            yield "legacy output"

        async def generate_events(self, prompt, system_instruction=None, **kwargs):
            async for event in BaseLLMProvider.generate_events(self, prompt, system_instruction=system_instruction, **kwargs):
                yield event

    set_llm_provider(LegacyStreamProvider())
    response = client.post(
        f"/api/v1/conversations/{conv_id}/chat", headers=HEADERS_A,
        json={"content": "legacy stream fact"},
    )
    assert response.status_code == 200
    assert '"generation_status": "unverified"' in response.text
    messages = client.get(f"/api/v1/conversations/{conv_id}/messages", headers=HEADERS_A).json()
    assert messages[-1]["generation_status"] == "unverified"


def test_document_stream_hides_split_internal_heading_and_matches_done_content():
    ws_id, conv_id = create_user_workspace_and_conversation(HEADERS_A)
    ws_uuid = uuid.UUID(ws_id)
    user_uuid = uuid.UUID(USER_A_ID)
    doc_id = uuid.uuid4()
    _IN_MEMORY_DOCUMENTS[doc_id] = Document(
        id=doc_id, workspace_id=ws_uuid, user_id=user_uuid,
        original_filename="Genetics.pdf", storage_path=f"{ws_id}/{doc_id}/Genetics.pdf",
        mime_type="application/pdf", file_size=128, status="processed",
        embedding_status="completed", created_at=datetime.now(timezone.utc),
    )
    content = "DNA is a double helix composed of adenine and thymine."
    vector = MockEmbeddingProvider().encode_batch([content])[0]
    _IN_MEMORY_CHUNKS[doc_id] = [DocumentChunk(
        id=uuid.uuid4(), document_id=doc_id, workspace_id=ws_uuid, user_id=user_uuid,
        chunk_index=0, content=content, page_number_start=2, page_number_end=2,
        token_count=10, embedding=vector, created_at=datetime.now(timezone.utc),
    )]
    set_llm_provider(MockLLMProvider(tokens=[
        "PEDAGOGICAL ", "MODE: DETAILED ", "GUIDANCE\n", "Leaked instruction. [Source 1]",
    ]))

    response = client.post(
        f"/api/v1/conversations/{conv_id}/chat", headers=HEADERS_A,
        json={"content": "DNA double helix adenine thymine", "chat_mode": "Full Solution"},
    )
    assert response.status_code == 200
    events = _parse_sse_events(response.text)
    completed = next(data for name, data in events if name == "completed")

    assert "PEDAGOGICAL MODE" not in response.text
    assert completed["content"] == "I couldn't produce a safe response to that request. Please try again."
    assert completed["citations"] == []


def test_chat_llm_provider_error_handling():
    """Verify provider error during C2 generation yields event: failed gracefully without leaking details."""
    ws_id, conv_id = create_user_workspace_and_conversation(HEADERS_A)
    ws_uuid = uuid.UUID(ws_id)
    u_uuid = uuid.UUID(USER_A_ID)

    doc_id = uuid.uuid4()
    _IN_MEMORY_DOCUMENTS[doc_id] = Document(
        id=doc_id,
        workspace_id=ws_uuid,
        user_id=u_uuid,
        original_filename="sample.pdf",
        storage_path="path",
        mime_type="application/pdf",
        file_size=10,
        status="processed",
        embedding_status="completed",
        created_at=datetime.now(timezone.utc),
    )

    content_text = "Quantum computing algorithms for factorizing numbers."
    emb_provider = MockEmbeddingProvider()
    vec = emb_provider.encode_batch([content_text])[0]

    _IN_MEMORY_CHUNKS[doc_id] = [
        DocumentChunk(
            id=uuid.uuid4(),
            document_id=doc_id,
            workspace_id=ws_uuid,
            user_id=u_uuid,
            chunk_index=0,
            content=content_text,
            page_number_start=1,
            page_number_end=1,
            token_count=8,
            embedding=vec,
            created_at=datetime.now(timezone.utc),
        )
    ]

    # Configure mock LLM to throw an LLMProviderError
    set_llm_provider(MockLLMProvider(simulate_error=LLMProviderError("Upstream service unavailable.")))

    res = client.post(
        f"/api/v1/conversations/{conv_id}/chat",
        headers=HEADERS_A,
        json={"content": "quantum computing algorithms"},
    )
    assert res.status_code == 200
    events = _parse_sse_events(res.text)
    assert events[-1][0] == "failed"
    assert events[-1][1]["generation_status"] == "failed"
    assert "could not be generated" in events[-1][1]["content"]
    assert "Upstream service unavailable" not in res.text
