"""Unit and integration tests for C2.6 asynchronous chat API, SSE, and cancellation."""
import asyncio
import json
import uuid
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient, ASGITransport

from app.core.security import AuthenticatedUser, get_current_user
from app.db.session import get_db, service_role_session
from app.main import app
from app.services.chat_generation_context import PreparedSnapshot
from app.services.chat_generation_sse import format_sse, stream_generation_lifecycle


TEST_USER_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
TEST_CONV_ID = uuid.UUID("22222222-2222-4222-8222-222222222222")
TEST_WORKSPACE_ID = uuid.UUID("33333333-3333-4333-8333-333333333333")
TEST_GEN_ID = uuid.UUID("44444444-4444-4444-8444-444444444444")
TEST_USER = AuthenticatedUser(id=TEST_USER_ID, email="tutor_test@example.com")


@pytest.fixture
def mock_user_auth():
    app.dependency_overrides[get_current_user] = lambda: TEST_USER
    yield TEST_USER
    app.dependency_overrides.pop(get_current_user, None)


@pytest.fixture
def mock_db():
    mock_session = AsyncMock()
    app.dependency_overrides[get_db] = lambda: mock_session
    yield mock_session
    app.dependency_overrides.pop(get_db, None)


def _mock_conversation(workspace_id=TEST_WORKSPACE_ID, version=1):
    mock = MagicMock()
    mock.id = TEST_CONV_ID
    mock.user_id = TEST_USER_ID
    mock.workspace_id = workspace_id
    mock.conversation_version = version
    return mock


@pytest.mark.asyncio
async def test_format_sse():
    """Verify that format_sse formats SSE data according to specification."""
    formatted = format_sse("accepted", {"generation_id": str(TEST_GEN_ID), "status": "accepted"})
    assert formatted.startswith("event: accepted\ndata: ")
    assert formatted.endswith("\n\n")
    data = json.loads(formatted.split("data: ")[1].strip())
    assert data["generation_id"] == str(TEST_GEN_ID)
    assert data["status"] == "accepted"


@pytest.mark.asyncio
async def test_stream_chat_direct_clarification(mock_user_auth, mock_db):
    """If reference resolution asks for clarification, return direct SSE completed."""
    with patch("app.services.conversation_service.ConversationService.get_conversation") as mock_get_conv, \
         patch("app.api.v1.chat.prepare_generation_context") as mock_prep, \
         patch("app.api.v1.chat.service_role_session") as mock_srs, \
         patch("app.services.conversation_service.ConversationService.create_direct_reply_message_pair") as mock_create_pair:

        mock_get_conv.return_value = _mock_conversation()
        mock_prep.return_value = {
            "type": "clarification",
            "message": "Which document do you mean: physics.pdf, math.pdf?",
            "normalized_mode": "Detailed Guidance",
        }
        fake_db = AsyncMock()
        mock_srs.return_value.__aenter__.return_value = fake_db
        mock_user_msg = MagicMock()
        mock_user_msg.id = uuid.uuid4()
        mock_asst_msg = MagicMock()
        mock_asst_msg.id = uuid.uuid4()
        mock_create_pair.return_value = (mock_user_msg, mock_asst_msg)

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat",
                json={"content": "Explain page 5", "chat_mode": "Detailed Guidance"},
            )
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            text = resp.text
            assert "event: accepted" in text
            assert "event: completed" in text
            assert "Which document do you mean" in text
            mock_create_pair.assert_awaited_once()
            assert mock_create_pair.call_args.kwargs["service_db"] is fake_db
            assert mock_create_pair.call_args.kwargs["assistant_generation_status"] == "completed"


@pytest.mark.asyncio
async def test_stream_chat_snapshot_acceptance_and_dispatch(mock_user_auth, mock_db):
    """Valid query produces snapshot acceptance, launches dispatch, and returns SSE stream."""
    with patch("app.services.conversation_service.ConversationService.get_conversation") as mock_get_conv, \
         patch("app.api.v1.chat.prepare_generation_context") as mock_prep, \
         patch("app.api.v1.chat.accept_generation_snapshot") as mock_accept, \
         patch("app.api.v1.chat.dispatch_generation") as mock_dispatch, \
         patch("app.api.v1.chat.stream_generation_lifecycle") as mock_stream_lifecycle:

        mock_get_conv.return_value = _mock_conversation()
        prepared_mock = MagicMock(spec=PreparedSnapshot)
        mock_prep.return_value = {
            "type": "snapshot",
            "prepared": prepared_mock,
            "normalized_mode": "Detailed Guidance",
            "fingerprint": "a" * 64,
            "selected_document_ids": [],
        }
        mock_accept.return_value = {"generation_id": TEST_GEN_ID, "state": "queued"}

        async def _fake_stream(*args, **kwargs):
            yield format_sse("accepted", {"generation_id": str(TEST_GEN_ID), "status": "accepted"})
            yield format_sse("queued", {"generation_id": str(TEST_GEN_ID), "status": "queued"})
            yield format_sse("completed", {"generation_id": str(TEST_GEN_ID), "status": "completed", "content": "Done"})

        mock_stream_lifecycle.side_effect = _fake_stream

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat",
                json={"content": "Explain mitosis", "chat_mode": "Detailed Guidance"},
            )
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            text = resp.text
            assert "event: accepted" in text
            assert "event: completed" in text
            assert mock_accept.called
            # Give loop a brief moment to run created task
            await asyncio.sleep(0.05)
            assert mock_dispatch.called


@pytest.mark.asyncio
async def test_cancel_endpoint_unauthorized_conversation(mock_user_auth, mock_db):
    """Cancelling a generation in an unowned or nonexistent conversation returns 404."""
    with patch("app.services.conversation_service.ConversationService.get_conversation") as mock_get_conv:
        mock_get_conv.return_value = None

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat/{TEST_GEN_ID}/cancel"
            )
            assert resp.status_code == 404


@pytest.mark.asyncio
async def test_cancel_endpoint_wrong_user_or_conversation(mock_user_auth, mock_db):
    """Cancelling a generation that belongs to another user or conversation returns 403."""
    with patch("app.services.conversation_service.ConversationService.get_conversation") as mock_get_conv, \
         patch("app.api.v1.chat.service_role_session") as mock_srs:

        mock_get_conv.return_value = _mock_conversation()
        fake_db = AsyncMock()
        mock_srs.return_value.__aenter__.return_value = fake_db

        # Row returns different user_id
        res_mock = MagicMock()
        res_mock.mappings().fetchone.return_value = {
            "generation_id": TEST_GEN_ID,
            "conversation_id": TEST_CONV_ID,
            "user_id": uuid.uuid4(),  # Different user
            "state": "running",
        }
        fake_db.execute.return_value = res_mock

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat/{TEST_GEN_ID}/cancel"
            )
            assert resp.status_code == 403


@pytest.mark.asyncio
async def test_cancel_endpoint_success(mock_user_auth, mock_db):
    """Cancelling an active generation invokes cancel RPC and returns updated status."""
    with patch("app.services.conversation_service.ConversationService.get_conversation") as mock_get_conv, \
         patch("app.api.v1.chat.service_role_session") as mock_srs:

        mock_get_conv.return_value = _mock_conversation()
        fake_db = AsyncMock()
        mock_srs.return_value.__aenter__.return_value = fake_db

        # 1st query verifies ownership
        res_owner = MagicMock()
        res_owner.mappings().fetchone.return_value = {
            "generation_id": TEST_GEN_ID,
            "conversation_id": TEST_CONV_ID,
            "user_id": TEST_USER_ID,
            "state": "running",
        }
        # 2nd query set_config
        # 3rd query cancel RPC
        res_cancel = MagicMock()
        res_cancel.mappings().fetchone.return_value = {
            "state": "cancel_requested",
            "assistant_message_id": None,
        }
        fake_db.execute.side_effect = [res_owner, MagicMock(), res_cancel]

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat/{TEST_GEN_ID}/cancel"
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["generation_id"] == str(TEST_GEN_ID)
            assert data["status"] == "cancel_requested"
            assert data["assistant_message_id"] is None


@pytest.mark.asyncio
async def test_sse_subscriber_lease_and_release():
    """Verify stream_generation_lifecycle registers subscriber and cleans up in finally."""
    fake_db = AsyncMock()
    statements = []

    async def _fake_exec(query, params=None):
        sql = str(query)
        statements.append(sql)
        res = MagicMock()
        if "FROM public.chat_generation_runs" in sql:
            res.mappings().fetchone.return_value = {
                "state": "completed",
                "assistant_message_id": None,
                "cancel_reason": None,
            }
        else:
            res.mappings().fetchone.return_value = None
        return res

    fake_db.execute.side_effect = _fake_exec

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def fake_session_factory():
        yield fake_db

    events = []
    async for event in stream_generation_lifecycle(
        generation_id=TEST_GEN_ID,
        user_id=TEST_USER_ID,
        session_factory=fake_session_factory,
        poll_interval=0.01,
    ):
        events.append(event)

    assert any("upsert_chat_generation_subscriber" in s for s in statements)
    assert any("release_chat_generation_subscriber" in s for s in statements)
    assert len(events) >= 2  # accepted + completed
    assert "event: accepted" in events[0]
    assert "event: completed" in events[-1]


@pytest.mark.asyncio
async def test_stream_generation_lifecycle_multi_step_transitions():
    """Verify stream_generation_lifecycle emits accepted -> queued -> running -> completed in order."""
    fake_db = AsyncMock()
    statements = []
    asst_msg_id = uuid.uuid4()

    run_states = iter([
        {"state": "queued", "assistant_message_id": None, "cancel_reason": None},
        {"state": "running", "assistant_message_id": None, "cancel_reason": None},
        {"state": "completed", "assistant_message_id": asst_msg_id, "cancel_reason": None},
    ])

    async def _fake_exec(query, params=None):
        sql = str(query)
        statements.append(sql)
        res = MagicMock()
        if "FROM public.chat_generation_runs" in sql:
            res.mappings().fetchone.return_value = next(run_states, None)
        elif "FROM public.messages" in sql:
            res.mappings().fetchone.return_value = {
                "id": asst_msg_id,
                "content": "Sequential transition completed message",
                "citations": [{"source_index": 1, "document_name": "test.pdf"}],
                "generation_status": "completed",
            }
        else:
            res.mappings().fetchone.return_value = None
        return res

    fake_db.execute.side_effect = _fake_exec

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def fake_session_factory():
        yield fake_db

    events = []
    async for event in stream_generation_lifecycle(
        generation_id=TEST_GEN_ID,
        user_id=TEST_USER_ID,
        session_factory=fake_session_factory,
        poll_interval=0.01,
    ):
        events.append(event)

    parsed: list[tuple[str, dict]] = []
    for raw in events:
        lines = [line for line in raw.strip().split("\n") if line]
        event_type = lines[0].replace("event: ", "").strip()
        data = json.loads(lines[1].replace("data: ", "").strip())
        parsed.append((event_type, data))

    event_names = [p[0] for p in parsed]
    assert event_names == ["accepted", "queued", "running", "completed"]
    assert parsed[0][1]["status"] == "accepted"
    assert parsed[1][1]["status"] == "queued"
    assert parsed[2][1]["status"] == "running"
    assert parsed[3][1]["status"] == "completed"
    assert parsed[3][1]["message_id"] == str(asst_msg_id)
    assert parsed[3][1]["content"] == "Sequential transition completed message"
    assert parsed[3][1]["citations"] == [{"source_index": 1, "document_name": "test.pdf"}]


@pytest.mark.asyncio
async def test_stream_generation_lifecycle_timeout_emits_failed():
    """Verify that when stream exceeds max_timeout, a failed event is yielded and stream halts."""
    fake_db = AsyncMock()

    async def _fake_exec(query, params=None):
        res = MagicMock()
        res.mappings().fetchone.return_value = {
            "state": "running",
            "assistant_message_id": None,
            "cancel_reason": None,
        }
        return res

    fake_db.execute.side_effect = _fake_exec

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def fake_session_factory():
        yield fake_db

    events = []
    async for event in stream_generation_lifecycle(
        generation_id=TEST_GEN_ID,
        user_id=TEST_USER_ID,
        session_factory=fake_session_factory,
        poll_interval=0.02,
        max_timeout=0.005,
    ):
        events.append(event)

    assert len(events) >= 2
    assert "event: accepted" in events[0]
    assert "event: failed" in events[-1]
    failed_data = json.loads(events[-1].split("data: ")[1].strip())
    assert failed_data["status"] == "failed"
    assert "timed out" in failed_data["error"]


@pytest.mark.asyncio
async def test_stream_generation_lifecycle_cancellation_releases_subscriber():
    """Verify subscriber lease is reliably released when client disconnects (generator cancelled)."""
    fake_db = AsyncMock()
    statements = []

    async def _fake_exec(query, params=None):
        sql = str(query)
        statements.append(sql)
        res = MagicMock()
        res.mappings().fetchone.return_value = {
            "state": "running",
            "assistant_message_id": None,
            "cancel_reason": None,
        }
        return res

    fake_db.execute.side_effect = _fake_exec

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def fake_session_factory():
        yield fake_db

    gen = stream_generation_lifecycle(
        generation_id=TEST_GEN_ID,
        user_id=TEST_USER_ID,
        session_factory=fake_session_factory,
        poll_interval=0.01,
    )

    first_event = await anext(gen)
    assert "event: accepted" in first_event

    second_event = await anext(gen)
    assert "event: running" in second_event

    # Subscriber is registered; now client disconnects and cancels generator
    await gen.aclose()

    assert any("upsert_chat_generation_subscriber" in s for s in statements)
    assert any("release_chat_generation_subscriber" in s for s in statements)


@pytest.mark.asyncio
async def test_stream_generation_lifecycle_emits_distinct_incomplete_event_with_metadata():
    """MAX_TOKENS incomplete run emits event: incomplete (not event: failed) with partial text and metadata."""
    fake_db = AsyncMock()
    asst_msg_id = uuid.uuid4()

    run_states = iter([
        {"state": "running", "assistant_message_id": None, "cancel_reason": None},
        {"state": "incomplete", "assistant_message_id": asst_msg_id, "cancel_reason": None},
    ])

    async def _fake_exec(query, params=None):
        sql = str(query)
        res = MagicMock()
        if "FROM public.chat_generation_runs" in sql:
            res.mappings().fetchone.return_value = next(run_states, None)
        elif "FROM public.messages" in sql:
            res.mappings().fetchone.return_value = {
                "id": asst_msg_id,
                "content": "Partial answer retained [Doc: notes.pdf, p. 2].",
                "citations": [{"document_name": "notes.pdf", "page_start": 2, "page_end": 2}],
                "generation_status": "incomplete",
                "generation_metadata": {
                    "finish_reason": "MAX_TOKENS",
                    "candidate_count": 1,
                    "model_version": "gemini-3.5-flash-lite",
                },
            }
        else:
            res.mappings().fetchone.return_value = None
        return res

    fake_db.execute.side_effect = _fake_exec

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def fake_session_factory():
        yield fake_db

    events = []
    async for event in stream_generation_lifecycle(
        generation_id=TEST_GEN_ID,
        user_id=TEST_USER_ID,
        session_factory=fake_session_factory,
        poll_interval=0.005,
    ):
        events.append(event)

    parsed = [
        (raw.splitlines()[0].removeprefix("event: ").strip(), json.loads(raw.splitlines()[1].removeprefix("data: ").strip()))
        for raw in events
    ]
    assert [name for name, _ in parsed] == ["accepted", "running", "incomplete"]
    terminal = parsed[-1][1]
    assert terminal["status"] == "incomplete"
    assert terminal["generation_status"] == "incomplete"
    assert terminal["message_id"] == str(asst_msg_id)
    assert "Partial answer retained" in terminal["content"]
    assert terminal["generation_metadata"]["finish_reason"] == "MAX_TOKENS"
    assert "error" not in terminal


@pytest.mark.asyncio
async def test_stream_generation_lifecycle_emits_interrupted_and_blocked_semantics():
    """Interrupted emits event: interrupted; blocked emits event: failed with generation_status=blocked."""
    from contextlib import asynccontextmanager

    for state, expected_event in (("interrupted", "interrupted"), ("blocked", "failed")):
        fake_db = AsyncMock()
        asst_msg_id = uuid.uuid4()

        async def _fake_exec(query, params=None, _state=state, _msg_id=asst_msg_id):
            sql = str(query)
            res = MagicMock()
            if "FROM public.chat_generation_runs" in sql:
                res.mappings().fetchone.return_value = {
                    "state": _state,
                    "assistant_message_id": _msg_id,
                    "cancel_reason": None,
                }
            elif "FROM public.messages" in sql:
                res.mappings().fetchone.return_value = {
                    "id": _msg_id,
                    "content": "Safe message",
                    "citations": [],
                    "generation_status": _state,
                    "generation_metadata": {"finish_reason": "SAFETY"} if _state == "blocked" else {"error_type": "LLMTimeoutError"},
                }
            else:
                res.mappings().fetchone.return_value = None
            return res

        fake_db.execute.side_effect = _fake_exec

        @asynccontextmanager
        async def fake_session_factory(_db=fake_db):
            yield _db

        events = []
        async for event in stream_generation_lifecycle(
            generation_id=TEST_GEN_ID,
            user_id=TEST_USER_ID,
            session_factory=fake_session_factory,
            poll_interval=0.005,
        ):
            events.append(event)

        parsed = [
            (raw.splitlines()[0].removeprefix("event: ").strip(), json.loads(raw.splitlines()[1].removeprefix("data: ").strip()))
            for raw in events
        ]
        assert parsed[-1][0] == expected_event
        assert parsed[-1][1]["generation_status"] == state
        assert parsed[-1][1]["generation_metadata"] is not None


@pytest.mark.asyncio
async def test_stream_generation_lifecycle_emits_stopping_status_for_cancel_requested():
    """L2 regression: cancel_requested emits event: status ('Stopping generation...'), not event: queued."""
    from contextlib import asynccontextmanager

    fake_db = AsyncMock()
    asst_msg_id = uuid.uuid4()
    run_states = iter([
        {"state": "running", "assistant_message_id": None, "cancel_reason": None},
        {"state": "cancel_requested", "assistant_message_id": None, "cancel_reason": "user_requested"},
        {"state": "interrupted", "assistant_message_id": asst_msg_id, "cancel_reason": "user_requested"},
    ])

    async def _fake_exec(query, params=None):
        sql = str(query)
        res = MagicMock()
        if "FROM public.chat_generation_runs" in sql:
            res.mappings().fetchone.return_value = next(run_states, None)
        elif "FROM public.messages" in sql:
            res.mappings().fetchone.return_value = {
                "id": asst_msg_id,
                "content": "",
                "citations": [],
                "generation_status": "interrupted",
                "generation_metadata": None,
            }
        else:
            res.mappings().fetchone.return_value = None
        return res

    fake_db.execute.side_effect = _fake_exec

    @asynccontextmanager
    async def fake_session_factory():
        yield fake_db

    events = []
    async for event in stream_generation_lifecycle(
        generation_id=TEST_GEN_ID,
        user_id=TEST_USER_ID,
        session_factory=fake_session_factory,
        poll_interval=0.005,
    ):
        events.append(event)

    parsed = [
        (raw.splitlines()[0].removeprefix("event: ").strip(), json.loads(raw.splitlines()[1].removeprefix("data: ").strip()))
        for raw in events
    ]
    assert [name for name, _ in parsed] == ["accepted", "running", "status", "interrupted"]
    assert parsed[2][1]["status"] == "cancel_requested"
    assert "Stopping" in parsed[2][1]["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("prep_type", [
    "clarification", "insufficient_evidence", "web_search_failed", "web_search_empty", "summary_failed",
])
async def test_direct_paths_reject_when_active_generation_exists(mock_user_auth, mock_db, prep_type):
    """M-1 regression: direct pre-snapshot paths return 409 Conflict via atomic RPC conflict error."""
    from app.services.conversation_service import ActiveGenerationConflictError

    with patch("app.services.conversation_service.ConversationService.get_conversation") as mock_get_conv, \
         patch("app.api.v1.chat.prepare_generation_context") as mock_prep, \
         patch("app.api.v1.chat.service_role_session") as mock_srs, \
         patch(
             "app.services.conversation_service.ConversationService.create_direct_reply_message_pair",
             AsyncMock(side_effect=ActiveGenerationConflictError("An active generation is already in progress for this conversation.")),
         ) as mock_direct_pair:

        mock_get_conv.return_value = _mock_conversation()
        mock_prep.return_value = {
            "type": prep_type,
            "message": "Direct reply message",
            "error_type": "WebSearchError" if "failed" in prep_type else None,
            "normalized_mode": "Detailed Guidance",
        }
        fake_db = AsyncMock()
        mock_srs.return_value.__aenter__.return_value = fake_db

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post(
                f"/api/v1/conversations/{TEST_CONV_ID}/chat",
                json={"content": "Concurrent question"},
            )
            assert resp.status_code == 409
            mock_direct_pair.assert_awaited_once()
            assert mock_direct_pair.call_args.kwargs["service_db"] is fake_db


@pytest.mark.asyncio
async def test_create_message_pair_rolls_back_atomically_on_commit_failure():
    """M2 regression: ConversationService.create_message_pair rolls back both messages on DB failure."""
    from app.schemas.message import MessageCreate
    from app.services.conversation_service import ConversationService

    fake_db = AsyncMock()
    fake_db.add = MagicMock()
    fake_db.commit.side_effect = RuntimeError("DB commit failed")

    with patch.object(ConversationService, "get_conversation", AsyncMock(return_value=_mock_conversation())):
        with pytest.raises(RuntimeError, match="DB commit failed"):
            await ConversationService.create_message_pair(
                db=fake_db,
                conversation_id=TEST_CONV_ID,
                user_id=TEST_USER_ID,
                user_data=MessageCreate(role="user", content="Question"),
                assistant_data=MessageCreate(role="assistant", content="Failure notice"),
                assistant_generation_status="failed",
                assistant_generation_metadata={"error_type": "DocumentSummaryError"},
            )

    assert fake_db.add.call_count == 2
    fake_db.rollback.assert_awaited_once()
